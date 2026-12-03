import os
import tempfile
import time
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
st.caption("Powered by LangChain, FAISS, and Gemini 2.5 Flash")

# Sidebar: API Key & PDF Upload
with st.sidebar:
    st.header("Configuration")
    try:
        default_key = st.secrets.get("GOOGLE_API_KEY", "")
    except Exception:
        default_key = ""
    api_key = st.text_input("Gemini API Key", value=default_key, type="password")
    
    uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])
    
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Helper: Process PDF and Build Vector Store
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

# Helper: Format retrieved docs with page numbers
def format_docs(docs):
    formatted = []
    for doc in docs:
        page_num = doc.metadata.get("page", 0) + 1
        formatted.append(f"[Page {page_num}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)

# Initialize Chat State
if "messages" not in st.session_state:
    st.session_state.messages = []

# Guardrails before running
if not api_key:
    st.info("👈 Enter your Gemini API Key in the sidebar to get started.")
    st.stop()

if not uploaded_file:
    st.info("👈 Upload a PDF in the sidebar to begin asking questions.")
    st.stop()

# Build / Load Cached Vector Store
vector_store, total_pages, total_chunks = build_vector_store(uploaded_file.getvalue(), api_key)
st.sidebar.success(f"Indexed **{total_pages} pages** into **{total_chunks} chunks**.")

# Display Existing Chat Messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("View Retrieved Source Chunks"):
                for src in msg["sources"]:
                    st.markdown(f"**Page {src['page']}**")
                    st.caption(src["text"])

# Chat Input & RAG Pipeline Execution
if prompt := st.chat_input("Ask a question about your PDF..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    retrieved_docs = retriever.invoke(prompt)

    system_prompt = (
        "You are a precise document assistant. Answer the user's question using ONLY "
        "the provided context. Cite page numbers inline like (Page X) whenever you reference "
        "information. If the answer is not in the context, state clearly that the document "
        "does not contain that information.\n\n"
        "Context:\n{context}"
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
        {"context": lambda _: format_docs(retrieved_docs), "question": RunnablePassthrough()}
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
                    st.caption(src["text"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources_data
    })