import uuid
import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="HR Intelligence RAG • Agentic AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS for an Interview-Ready, Modern Glassmorphic UI
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #312e81 100%);
        border: 1px solid rgba(129, 140, 248, 0.25);
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.25);
        color: #f8fafc;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0;
        background: linear-gradient(90deg, #e0e7ff, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        color: #cbd5e1;
        font-size: 0.92rem;
        margin-top: 0.35rem;
        margin-bottom: 0.85rem;
    }
    .pipeline-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
    }
    .pill {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 999px;
        padding: 0.25rem 0.75rem;
        font-size: 0.78rem;
        color: #e2e8f0;
        font-weight: 500;
    }
    .pill-arrow {
        color: #38bdf8;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .status-badge-ok {
        display: inline-block;
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .status-badge-err {
        display: inline-block;
        background: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.35);
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .hitl-card {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.12), rgba(217, 119, 6, 0.06));
        border: 1px solid rgba(245, 158, 11, 0.45);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.75rem 0;
    }
    .source-card {
        background: rgba(15, 23, 42, 0.04);
        border-left: 3px solid #6366f1;
        border-radius: 6px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 0.55rem;
        font-size: 0.86rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "user_id" not in st.session_state:
    st.session_state.user_id = f"session-{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_hitl" not in st.session_state:
    st.session_state.pending_hitl = None
if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None


def fetch_health():
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=4)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


def send_query(question: str):
    payload = {"user_id": st.session_state.user_id, "question": question}
    resp = requests.post(f"{API_BASE_URL}/query", json=payload, timeout=90)
    resp.raise_for_status()
    return resp.json()


def send_approval(decision: str):
    payload = {"user_id": st.session_state.user_id, "decision": decision}
    resp = requests.post(f"{API_BASE_URL}/approve", json=payload, timeout=90)
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Sidebar: Telemetry, Knowledge Base & Quick Prompts
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚡ System Telemetry")
    health = fetch_health()
    if health:
        st.markdown('<span class="status-badge-ok">● Backend Online</span>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        col1.metric("Index", health.get("index_name", "hrdocument"))
        vec_count = health.get("vector_count", 0)
        col2.metric("Vectors", vec_count if vec_count >= 0 else "N/A")
        st.caption(f"Namespace: `{health.get('namespace', 'hr-document')}`")
    else:
        st.markdown('<span class="status-badge-err">● Backend Offline</span>', unsafe_allow_html=True)
        st.warning("Start FastAPI server on port 8000.")

    st.divider()
    st.markdown("### 📚 Knowledge Base")
    if st.button("📥 Ingest `hrdocument.pdf`", use_container_width=True):
        with st.spinner("Chunking & embedding into Pinecone..."):
            try:
                r = requests.post(f"{API_BASE_URL}/ingest", timeout=120)
                if r.status_code == 200:
                    data = r.json()
                    st.success(f"Ingested {data['chunks_ingested']} chunks!")
                    st.rerun()
                else:
                    st.error(r.text)
            except Exception as e:
                st.error(f"Error: {e}")

    uploaded_file = st.file_uploader("Upload additional HR PDF", type=["pdf"])
    if uploaded_file is not None:
        if st.button("🚀 Upload & Index PDF", use_container_width=True):
            with st.spinner(f"Indexing {uploaded_file.name}..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    r = requests.post(f"{API_BASE_URL}/upload", files=files, timeout=120)
                    if r.status_code == 200:
                        data = r.json()
                        st.success(f"Indexed {data['chunks_ingested']} chunks from {data['file']}!")
                        st.rerun()
                    else:
                        st.error(r.text)
                except Exception as e:
                    st.error(f"Upload failed: {e}")

    st.divider()
    st.markdown("### 🎯 Demo Prompts")
    demo_prompts = [
        "What is the PTO and annual leave policy?",
        "Explain the remote work and working hours policy.",
        "Summarize employee benefits and save the summary to policy_summary.txt",
    ]
    for idx, p in enumerate(demo_prompts):
        if st.button(f"💬 {p[:42]}...", key=f"demo_{idx}", use_container_width=True):
            st.session_state.queued_prompt = p
            st.rerun()

    st.divider()
    st.caption(f"Thread ID: `{st.session_state.user_id}`")
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_hitl = None
        st.session_state.user_id = f"session-{uuid.uuid4().hex[:8]}"
        st.rerun()


# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🧠 HR Intelligence RAG Assistant</div>
        <div class="hero-subtitle">
            End-to-End Agentic RAG Pipeline with LLM Query Expansion, Pinecone Vector Search & Human-in-the-Loop Guardrails
        </div>
        <div class="pipeline-pills">
            <span class="pill">1. User Query</span>
            <span class="pill-arrow">→</span>
            <span class="pill">2. LLM Query Expansion</span>
            <span class="pill-arrow">→</span>
            <span class="pill">3. Pinecone Cosine Search</span>
            <span class="pill-arrow">→</span>
            <span class="pill">4. GPT-4o-mini Agent</span>
            <span class="pill-arrow">→</span>
            <span class="pill">5. HITL Approval</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Chat History Rendering
# ---------------------------------------------------------------------------
if not st.session_state.messages:
    st.info(
        "👋 **Welcome!** Ask any question about your HR documents, or pick a **Demo Prompt** from the sidebar. "
        "Try asking to *save* a summary to trigger the **Human-in-the-Loop** approval workflow!"
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            enhanced_q = msg.get("enhanced_query")
            sources = msg.get("sources", [])
            if enhanced_q or sources:
                with st.expander("🔍 RAG Inspector (Query Expansion & Retrieved Sources)", expanded=False):
                    if enhanced_q:
                        st.markdown(f"**✨ Enhanced Search Query:** `{enhanced_q}`")
                    if sources:
                        st.markdown(f"**📄 Top {len(sources)} Retrieved Chunks:**")
                        for i, src in enumerate(sources, 1):
                            score = src.get("score", 0.0)
                            page = src.get("page", "N/A")
                            content = src.get("content", "")
                            st.markdown(
                                f"""
                                <div class="source-card">
                                    <strong>Chunk #{i}</strong> • Page: <code>{page}</code> • Similarity Score: <code>{score:.4f}</code><br/>
                                    <span>{content[:350]}{"..." if len(content) > 350 else ""}</span>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

# ---------------------------------------------------------------------------
# Human-in-the-Loop (HITL) Approval Banner
# ---------------------------------------------------------------------------
if st.session_state.pending_hitl is not None:
    pending = st.session_state.pending_hitl
    st.markdown(
        f"""
        <div class="hitl-card">
            <strong>⚠️ Human-in-the-Loop Approval Required</strong><br/>
            The agent paused before executing <code>write_results_to_file</code>.<br/>
            <small>Pending action details: <code>{pending}</code></small>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, _ = st.columns([1, 1, 3])
    if c1.button("✅ Approve & Execute", type="primary", use_container_width=True):
        with st.spinner("Resuming agent..."):
            try:
                res = send_approval("approve")
                st.session_state.pending_hitl = None
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": res.get("answer", "Action approved."),
                        "enhanced_query": res.get("enhanced_query"),
                        "sources": res.get("sources", []),
                    }
                )
                st.rerun()
            except Exception as e:
                st.error(f"Approval error: {e}")

    if c2.button("❌ Reject", use_container_width=True):
        with st.spinner("Sending rejection..."):
            try:
                res = send_approval("reject")
                st.session_state.pending_hitl = None
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": res.get("answer", "Action rejected by user."),
                        "enhanced_query": res.get("enhanced_query"),
                        "sources": res.get("sources", []),
                    }
                )
                st.rerun()
            except Exception as e:
                st.error(f"Rejection error: {e}")

# ---------------------------------------------------------------------------
# Chat Input & Execution
# ---------------------------------------------------------------------------
prompt = st.chat_input("Ask an HR policy question (e.g., 'What is the PTO policy?')...")
if st.session_state.queued_prompt:
    prompt = st.session_state.queued_prompt
    st.session_state.queued_prompt = None

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching Pinecone & reasoning..."):
            try:
                res = send_query(prompt)
                if res.get("status") == "interrupted":
                    st.session_state.pending_hitl = res.get("pending_action", {})
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": "⏸️ **Paused for Human Approval:** I need your permission to write the results to a file.",
                            "enhanced_query": res.get("enhanced_query"),
                            "sources": res.get("sources", []),
                        }
                    )
                    st.rerun()
                else:
                    answer = res.get("answer", "No response.")
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "enhanced_query": res.get("enhanced_query"),
                            "sources": res.get("sources", []),
                        }
                    )
                    st.rerun()
            except Exception as e:
                st.error(f"Error communicating with backend: {e}")
