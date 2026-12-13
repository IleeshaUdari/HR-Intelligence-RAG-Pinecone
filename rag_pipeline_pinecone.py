import os
import tempfile
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pinecone import Pinecone, ServerlessSpec
from pydantic import BaseModel

load_dotenv()

# ---------------------------------------------------------------------------
# Pinecone & Vector Store Setup
# ---------------------------------------------------------------------------
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

index_name = "hrdocument"
namespace = "hr-document"

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=1536,  # Matches text-embedding-3-small
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print(f"Index '{index_name}' created successfully.")
else:
    print(f"Index '{index_name}' already exists. Using the existing index.")

index = pc.Index(index_name)

embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
)

vector_store = PineconeVectorStore(
    index_name=index_name,
    embedding=embedding_model,
    namespace=namespace,
)

# ---------------------------------------------------------------------------
# LLM Setup
# ---------------------------------------------------------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
ollama_model = ChatOllama(model="llama3.2:latest")

# Stores per-request retrieval metadata so the API/UI can display sources
_last_retrieval_trace: Dict[str, Any] = {
    "enhanced_query": None,
    "sources": [],
}


def enhance_query_with_llm(user_query: str) -> str:
    """Enhance user query with an LLM for better semantic search."""
    enhancement_prompt = f"""
    You are a query optimization expert for an HR knowledge base.
    Expand the query to improve document retrieval.

    Original query: {user_query}

    Instructions:
    1.) Expand abbreviations (PTO - paid time off, HR - Human Resources)
    2.) Include relevant HR keywords
    3.) Return only the enhanced query (no explanations)
    """

    try:
        response = ollama_model.invoke(enhancement_prompt)
        return response.content.strip()
    except Exception:
        # Graceful fallback to OpenAI if local Ollama is not running
        try:
            response = llm.invoke(enhancement_prompt)
            return response.content.strip()
        except Exception as e:
            print(f"Query enhancement fallback error: {e}")
            return user_query


@tool
def retrieve_context(query: str, num_results: int = 3) -> str:
    """Retrieve relevant context from HR documents in the Pinecone vector database."""
    enhanced_query = enhance_query_with_llm(query)
    retrieved_docs = vector_store.similarity_search_with_score(
        enhanced_query, k=num_results
    )

    sources = []
    formatted_chunks = []
    for doc, score in retrieved_docs:
        page = doc.metadata.get("page", "N/A")
        source = doc.metadata.get("source", "hrdocument.pdf")
        sources.append(
            {
                "score": round(float(score), 4),
                "page": page,
                "source": source,
                "content": doc.page_content,
            }
        )
        formatted_chunks.append(
            f"[Score: {score:.4f}] {doc.metadata}\n{doc.page_content}"
        )

    _last_retrieval_trace["enhanced_query"] = enhanced_query
    _last_retrieval_trace["sources"] = sources

    results = "\n\n".join(formatted_chunks)
    return results if results else "No relevant documents found in the knowledge base."


@tool
def write_results_to_file(contents: str, filename: str = "query_results.txt") -> str:
    """
    Write query results to a file for persistent storage.
    :param contents: The result content to write
    :param filename: Target filename (default: query_results.txt)
    :return: Completion message
    """
    try:
        with open(filename, "a", encoding="utf-8") as f:
            f.write(contents + "\n")
        return f"Successfully wrote {len(contents)} characters to {filename}."
    except Exception as e:
        return f"Error occurred: {str(e)}"


system_prompt = """
You are an HR Assistant with access to tools:
1.) retrieve_context: use this to retrieve context on HR knowledge
2.) write_results_to_file: use this ONLY when the user explicitly asks to save, export, or write results to a file.

Use the tools to provide accurate, well-sourced answers about HR topics.
Be clear about what information comes from the document.
If you cannot find the answer from the retrieved context, say so clearly and do not invent answers.
"""

agent = create_agent(
    model=llm,
    tools=[retrieve_context, write_results_to_file],
    system_prompt=system_prompt,
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "retrieve_context": False,
                "write_results_to_file": True,
            }
        )
    ],
    checkpointer=InMemorySaver(),
)


def ingest_pdf(file_path: str) -> int:
    """Load, split, and upsert a PDF document into Pinecone."""
    loader = PyPDFLoader(file_path, mode="page")
    all_splits = text_splitter.split_documents(loader.load())
    if all_splits:
        vector_store.add_documents(documents=all_splits)
    return len(all_splits)


# ---------------------------------------------------------------------------
# FastAPI Models & Endpoints
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    user_id: str
    question: str


class SourceItem(BaseModel):
    score: float
    page: Any
    source: str
    content: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    user_id: str
    message: str
    status: str
    enhanced_query: Optional[str] = None
    sources: List[SourceItem] = []
    pending_action: Optional[Dict[str, Any]] = None


class ApproveRequest(BaseModel):
    user_id: str
    decision: str  # "approve" or "reject"


app = FastAPI(title="HR Assistant RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    try:
        stats = index.describe_index_stats()
        ns_stats = stats.get("namespaces", {}).get(namespace, {})
        vector_count = ns_stats.get("vector_count", 0)
    except Exception:
        vector_count = -1
    return {
        "status": "healthy",
        "index_name": index_name,
        "namespace": namespace,
        "vector_count": vector_count,
    }


@app.post("/ingest")
def ingest_default_document():
    if not os.path.exists("hrdocument.pdf"):
        raise HTTPException(status_code=404, detail="hrdocument.pdf not found")
    count = ingest_pdf("hrdocument.pdf")
    return {"status": "success", "chunks_ingested": count, "file": "hrdocument.pdf"}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        count = ingest_pdf(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return {"status": "success", "chunks_ingested": count, "file": file.filename}


@app.post("/query", response_model=QueryResponse)
def query_rag(req: QueryRequest):
    _last_retrieval_trace["enhanced_query"] = None
    _last_retrieval_trace["sources"] = []

    config = {"configurable": {"thread_id": req.user_id}}
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": req.question}]},
            config=config,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if "__interrupt__" in result:
        interrupt_info = result["__interrupt__"][0]
        action_requests = getattr(interrupt_info, "value", {}).get(
            "action_requests", []
        )
        pending = action_requests[0] if action_requests else {"action": "write_results_to_file"}
        return QueryResponse(
            question=req.question,
            answer="",
            user_id=req.user_id,
            message="Human-in-the-Loop approval required before writing to file.",
            status="interrupted",
            enhanced_query=_last_retrieval_trace["enhanced_query"],
            sources=_last_retrieval_trace["sources"],
            pending_action=pending,
        )

    answer = result["messages"][-1].content if "messages" in result else "No response."
    return QueryResponse(
        question=req.question,
        answer=answer,
        user_id=req.user_id,
        message="Query completed successfully.",
        status="completed",
        enhanced_query=_last_retrieval_trace["enhanced_query"],
        sources=_last_retrieval_trace["sources"],
    )


@app.post("/approve", response_model=QueryResponse)
def approve_and_continue(req: ApproveRequest):
    decision = req.decision.lower().strip()
    if decision not in ("approve", "reject"):
        raise HTTPException(
            status_code=400, detail="Decision must be 'approve' or 'reject'."
        )

    config = {"configurable": {"thread_id": req.user_id}}
    try:
        result = agent.invoke(
            Command(resume={"decisions": [{"type": decision}]}),
            config=config,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    answer = result["messages"][-1].content if "messages" in result else "No response."
    return QueryResponse(
        question="",
        answer=answer,
        user_id=req.user_id,
        message=f"Action {decision}d by human.",
        status="completed",
        enhanced_query=_last_retrieval_trace["enhanced_query"],
        sources=_last_retrieval_trace["sources"],
    )
