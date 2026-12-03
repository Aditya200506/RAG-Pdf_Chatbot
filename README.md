# 📄 RAG PDF Question-Answering Chatbot

An end-to-end Retrieval-Augmented Generation (RAG) web application that allows users to upload any PDF document and ask natural-language questions grounded strictly in the document's contents, complete with inline page citations and inspectable source chunks.

## Architecture & Tech Stack
- **Frontend:** Streamlit
- **Orchestration:** LangChain (`LCEL`)
- **PDF Parsing & Chunking:** `PyPDFLoader` + `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`)
- **Embeddings:** Google Gemini `models/text-embedding-004`
- **Vector Store:** FAISS (in-memory similarity search, `k=4`)
- **LLM:** `gemini-2.5-flash` (`temperature=0.2`)

## Run Locally
```bash
git clone [https://github.com/Aditya200506/RAG-Pdf_Chatbot.git](https://github.com/Aditya200506/RAG-Pdf_Chatbot.git)
cd RAG-Pdf_Chatbot
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py