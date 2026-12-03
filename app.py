import os
import json
import time
import sqlite3
import tempfile
from datetime import datetime
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Page Configuration
st.set_page_config(page_title="RAG PDF Q&A Chatbot", page_icon="📄", layout="wide")
st.title("📄 RAG PDF Question-Answering Chatbot")
st.caption("Powered by LangChain, FAISS, and Gemini 3.5 Flash-Lite")

# --- SQLite Persistent Chat Storage ---
DB_PATH = "chat_history.db"

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT,
                created_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                role TEXT,
                content TEXT,
                sources TEXT
            )
        """)

def get_sessions():
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute(
            "SELECT id, title FROM sessions ORDER BY created_at DESC"
        ).fetchall()

def create_session(title="New Chat"):
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO sessions (id, title, created_at) VALUES (?, ?, ?)",
            (session_id, title, datetime.now().isoformat())
        )
    return session_id

def update_session_title(session_id, title):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("UPDATE sessions SET title = ? WHERE id = ?", (title, session_id))

def delete_session(session_id):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

def load_messages(session_id):
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT role, content, sources FROM messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,)
        ).fetchall()
    msgs = []
    for role, content, sources_json in rows:
        msg = {"role": role, "content": content}
        if sources_json:
            msg["sources"] = json.loads(sources_json)
        msgs.append(msg)
    return msgs

def save_message(session_id, role, content, sources=None):
    sources_json = json.dumps(sources) if sources else None
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, sources) VALUES (?, ?, ?, ?)",
            (session_id, role, content, sources_json)
        )

init_db()

# Ensure an active session exists
sessions = get_sessions()
if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = sessions[0][0] if sessions else create_session()

# --- Sidebar: Configuration & Saved Chats ---
with st.sidebar:
    st.header("Configuration")
    try:
        default_key = st.secrets.get("GOOGLE_API_KEY", "")
    except Exception:
        default_key = ""
    api_key = st.text_input("Gemini API Key", value=default_key, type="password")

    uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

    st.divider()
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.current_session_id = create_session("New Chat")
        st.rerun()

    st.subheader("Saved Chats")
    for sess_id, title in get_sessions():
        col1, col2 = st.columns([0.82, 0.18])
        label = f"💬 {title}" if sess_id == st.session_state.current_session_id else title
        if col1.button(label, key=f"sel_{sess_id}", use_container_width=True):
            st.session_state.current_session_id = sess_id
            st.rerun()
        if col2.button("🗑️", key=f"del_{sess_id}"):
            delete_session(sess_id)
            remaining = get_sessions()
            st.session_state.current_session_id = remaining[0][0] if remaining else create_session()
            st.rerun()

# --- Helper: Process PDF and Build Vector Store ---
@st.cache_resource(show_spinner="Indexing PDF chunks into FAISS...")
def build_vector_store(file_bytes: bytes, google_api_key: str):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name

    try:
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = splitter.split_documents(docs)

        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=google_api_key
        )

        batch_size = 80
        vector_store = None
        progress_bar = st.progress(0, text="Embedding document chunks...")

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            if vector_store is None:
                vector_store = FAISS.from_documents(batch, embeddings)
            else:
                vector_store.add_documents(batch)

            progress = min((i + batch_size) / len(chunks), 1.0)
            progress_bar.progress(progress, text=f"Embedded {min(i + batch_size, len(chunks))}/{len(chunks)} chunks...")

            if i + batch_size < len(chunks):
                time.sleep(60)

        progress_bar.empty()
        return vector_store, len(docs), len(chunks)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def format_docs(docs):
    formatted = []
    for doc in docs:
        page_num = doc.metadata.get("page", 0) + 1
        formatted.append(f"[Page {page_num}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)

# Load messages for the active chat thread
current_messages = load_messages(st.session_state.current_session_id)

# Display Existing Chat Messages (even before uploading a new PDF)
for msg in current_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("View Retrieved Source Chunks"):
                for src in msg["sources"]:
                    st.markdown(f"**Page {src['page']}**")
                    st.text(src["text"])

# Guardrails for new questions
if not api_key:
    st.info("👈 Enter your Gemini API Key in the sidebar to ask new questions.")
    st.stop()

if not uploaded_file:
    st.info("👈 Upload a PDF in the sidebar to ask questions (or browse your Saved Chats above).")
    st.stop()

# Build / Load Cached Vector Store
vector_store, total_pages, total_chunks = build_vector_store(uploaded_file.getvalue(), api_key)
st.sidebar.success(f"Indexed **{total_pages} pages** into **{total_chunks} chunks**.")

# Auto-title new chat sessions with the PDF filename
current_title = dict(get_sessions()).get(st.session_state.current_session_id, "New Chat")
if current_title == "New Chat":
    update_session_title(st.session_state.current_session_id, uploaded_file.name)

# Chat Input & RAG Pipeline Execution
if prompt := st.chat_input("Ask a question about your PDF..."):
    save_message(st.session_state.current_session_id, "user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    retrieved_docs = retriever.invoke(prompt)

    # Include last 6 messages as short-term conversation context for follow-ups
    history_text = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in current_messages[-6:]
    )

    system_prompt = (
        "You are a precise document assistant. Answer the user's question using ONLY "
        "the provided document context and prior conversation history. Note that context "
        "from scanned notes may contain minor OCR typos—interpret obvious spelling errors "
        "from context without inventing facts. Cite page numbers inline like (Page X). "
        "If the answer is not in the context, state clearly that the document does not contain "
        "that information.\n\n"
        "Recent Conversation:\n{history}\n\n"
        "Document Context:\n{context}"
    )
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}")
    ])

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key
    )

    rag_chain = (
        {
            "context": lambda _: format_docs(retrieved_docs),
            "history": lambda _: history_text,
            "question": RunnablePassthrough()
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )

    with st.chat_message("assistant"):
        with st.spinner("Generating grounded answer..."):
            answer = rag_chain.invoke(prompt)
            st.markdown(answer)

            sources_data = [
                {"page": d.metadata.get("page", 0) + 1, "text": d.page_content}
                for d in retrieved_docs
            ]
            with st.expander("View Retrieved Source Chunks"):
                for src in sources_data:
                    st.markdown(f"**Page {src['page']}**")
                    st.text(src["text"])

    save_message(st.session_state.current_session_id, "assistant", answer, sources_data)