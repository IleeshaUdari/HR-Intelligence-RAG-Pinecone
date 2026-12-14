# 🏢 HR Intelligence RAG Assistant — Enterprise Policy & Document Q&A System

## Pinecone-Powered Retrieval-Augmented Generation (RAG) & HR Policy Assistant

An enterprise HR document intelligence assistant built with FastAPI, Pinecone, and Streamlit that ingests internal HR policy PDFs, indexes semantic embeddings in a cloud vector database, and delivers accurate, policy-grounded answers through an interactive assistant interface.

The system combines:

- Document ingestion & vector indexing pipeline (`rag_ingestion.py`)
- Pinecone semantic retrieval & RAG inference engine (`rag_pipeline_pinecone.py`, `rag_pipeline.py`)
- Interactive HR policy assistant UI built with Streamlit & FastAPI (`app.py`)

---

# 📌 Project Overview

Employees and HR teams frequently spend valuable time searching through lengthy policy manuals due to:

- Dense PDF handbooks covering leave, onboarding, benefits, compliance, and remote work
- Time-consuming manual keyword searches that miss contextually related clauses
- Risk of inaccurate or outdated answers when staff rely on memory or generic AI tools
- Need for persistent, scalable cloud vector search across enterprise documents (`hrdocument.pdf`)

This system solves enterprise HR knowledge retrieval by combining automated PDF chunking, Pinecone vector storage, and grounded RAG answer generation.

The policy intelligence is generated using:

- Automated PDF parsing, text chunking & embedding ingestion (`rag_ingestion.py`)
- Cloud semantic vector search powered by Pinecone (`rag_pipeline_pinecone.py`)
- Grounded LLM answer synthesis anchored strictly to HR policy excerpts (`rag_pipeline.py`)
- Interactive Streamlit HR assistant interface (`app.py`)

---

# 🎯 Project Objectives

The objectives of this system are:

- Automate ingestion and semantic indexing of HR policy documents (`hrdocument.pdf`)
- Store and query high-dimensional document embeddings in Pinecone vector database
- Deliver accurate, grounded answers to employee HR policy questions
- Eliminate hallucinations by restricting responses to retrieved policy context
- Provide a clean, intuitive Streamlit interface for instant HR self-service

---

# 🧠 AI & Vector Architecture

## Core RAG & Vector Search Engine

### Pinecone + RAG Ingestion & Retrieval Pipelines

The system uses a decoupled ingestion (`rag_ingestion.py`) and retrieval (`rag_pipeline_pinecone.py`) architecture because:

- Separates offline document chunking and Pinecone upsert operations from live query inference
- Enables fast, scalable semantic similarity search via Pinecone cloud indexes
- Grounds every LLM answer in retrieved HR document passages to prevent policy misinformation
- Supports modular switching or comparison between Pinecone cloud retrieval (`rag_pipeline_pinecone.py`) and core RAG pipelines (`rag_pipeline.py`)

---

# 🔍 Document Ingestion & Retrieval Pipeline

The platform processes enterprise HR documents across structured RAG stages.

## Document Ingestion & Chunking (`rag_ingestion.py`)

Includes:

- Loading and extracting text from HR policy PDFs (`hrdocument.pdf`)
- Splitting long policy sections into overlapping semantic chunks
- Generating dense vector embeddings for each document chunk
- Upserting embeddings and metadata into the Pinecone vector index

---

## Semantic Retrieval & Grounded Synthesis (`rag_pipeline_pinecone.py`)

Employee questions are answered through similarity search and context grounding:

- Converting user HR queries into vector embeddings
- Retrieving top-$k$ most relevant policy chunks from Pinecone
- Injecting retrieved passages into a grounded RAG prompt
- Generating clear, accurate, policy-compliant answers

---

## Hallucination & Policy Accuracy Control

The RAG pipeline maintains enterprise reliability by:

- Restricting LLM answers strictly to retrieved HR handbook context
- Returning clear fallback responses when a topic is not covered in `hrdocument.pdf`
- Keeping document indexing (`rag_ingestion.py`) cleanly separated from live UI queries (`app.py`)

---

# 🏗 System Architecture

```text
HR Policy Document (hrdocument.pdf)
 ↓
Document Chunking & Embedding Ingestion (rag_ingestion.py)
 ↓
Pinecone Cloud Vector Database
 ↕ (Semantic Similarity Search)
User Query → Streamlit HR Assistant UI (app.py)
 ↓
Pinecone RAG Pipeline (rag_pipeline_pinecone.py / rag_pipeline.py)
 ↓
Grounded HR Policy Answer
```

---

# 🖥 User Interface (Streamlit)

The frontend assistant was developed using:

## Streamlit

The UI allows employees and HR managers to query company policies naturally without running backend scripts manually.

Users can:

- Ask natural-language questions about HR policies, leave rules, and company guidelines
- Trigger or verify document indexing workflows
- Inspect clear, structured answers grounded in official HR documentation
- Interact with the assistant through a clean conversational interface

---

# ✨ UI Features

## Policy Query & Knowledge Panel

The user can interact with:

- Natural-language HR policy question input
- Document ingestion / knowledge base status indicators
- Sample HR policy starter questions

---

## RAG Execution Process

The application:

1. Ingests and indexes `hrdocument.pdf` into Pinecone via `rag_ingestion.py`
2. Receives employee policy question in Streamlit (`app.py`)
3. Queries Pinecone for top matching policy chunks via `rag_pipeline_pinecone.py`
4. Synthesizes a grounded response using the retrieved context
5. Displays the policy-backed answer in the UI

---

## Output

The application displays:

- Accurate, policy-grounded HR answers
- Clear breakdowns of rules, eligibility, and procedures
- Consistent responses backed by indexed HR documents

---

# 🛠 Technology Stack

## Programming

- Python

## Backend & API

- FastAPI
- Uvicorn

## AI, RAG & Vector Database

- Pinecone Vector Database (`rag_pipeline_pinecone.py`)
- RAG Ingestion & Retrieval Pipelines (`rag_ingestion.py`, `rag_pipeline.py`)
- Embeddings & LLM Reasoning

## Frontend

- Streamlit (`app.py`)

## Development Tools

- Visual Studio Code
- Git

---

# 📂 Project Structure

```text
HR-Intelligence-RAG-Pinecone/
│
├── app.py
│     Streamlit HR Policy Assistant UI & FastAPI integration
│
├── hrdocument.pdf
│     Source enterprise HR policy & handbook document
│
├── rag_ingestion.py
│     PDF parsing, text chunking, embedding generation & Pinecone upsert script
│
├── rag_pipeline_pinecone.py
│     Pinecone vector retrieval & grounded RAG inference pipeline
│
├── rag_pipeline.py
│     Core RAG orchestration & prompt pipeline
│
├── requirements.txt
│     Project dependencies
│
├── .gitignore
│     Git ignore rules
│
└── README.md
```

---

# ⚙ Installation

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Configure environment variables

Set your Pinecone and LLM API keys in a `.env` file or system environment:

```env
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=hr-intelligence-index
OPENAI_API_KEY=your_openai_api_key_here
```

---

# ▶ Run Application

## Step 1: Ingest HR Document into Pinecone

```bash
python rag_ingestion.py
```

## Step 2: Start the Streamlit HR Assistant

```bash
streamlit run app.py
```

The application will open in your browser.

---

# 🔄 System Workflow

```text
HR Document (hrdocument.pdf)
        ↓
Chunking & Embedding (rag_ingestion.py)
        ↓
Pinecone Vector Index Storage
        ↓
Employee Policy Question (app.py)
        ↓
Semantic Vector Retrieval (rag_pipeline_pinecone.py)
        ↓
Context-Grounded LLM Synthesis
        ↓
Accurate HR Policy Response
```

---

# 📊 System Evaluation

The HR RAG assistant is evaluated using:

## Answer Groundedness

Verifies that responses strictly reflect official rules stated in `hrdocument.pdf`.

---

## Retrieval Precision

Measures semantic search relevance from Pinecone vector queries across policy topics.

---

## Query Latency

Tracks end-to-end Pinecone retrieval and LLM generation response time.

---

# 🌐 Repository Visibility

This is a **Public Repository**.

The source code, Pinecone ingestion scripts, RAG pipelines, sample HR policy document, and Streamlit UI are open for portfolio review and demonstration.

---

# 🚀 Future Improvements

Future upgrades:

- Multi-document upload support directly inside the Streamlit sidebar
- Exact page number and section citation badges for every policy answer
- Hybrid search combining Pinecone dense vectors with BM25 keyword matching
- Role-based access control for confidential HR vs. general employee policies
- Cloud deployment with Docker
- Conversation memory for multi-turn HR follow-up questions

---

# 👨‍💻 Developed By

 FastAPI + Pinecone + RAG + Streamlit Application Built ❤️ by <a href="https://github.com/IleeshaUdari"><strong>M.G.Ileesha Udari Sasmitha</strong></a>
````[cite: 13]
