# AI Document Q&A Application (RAG)

A beginner-friendly Retrieval-Augmented Generation (RAG) web application built using **Python**, **Streamlit**, **PyPDF**, **Sentence Transformers**, **FAISS**, and the **Groq API**.

---

## 📌 Core Concepts Explained

### 1. What is RAG (Retrieval-Augmented Generation)?
RAG is a technique in AI that enhances Large Language Model (LLM) responses by grounding them on custom, external documents (like your uploaded PDF). 

Standard LLMs only know what they were trained on. With RAG:
1. We retrieve relevant sections of your uploaded document based on your question.
2. We feed those exact sections to the LLM alongside your question.
3. The LLM answers your question based *only* on the retrieved context.

### 2. Why are Embeddings used?
Computers cannot directly compare raw text strings to find conceptual similarity. **Embeddings** convert text chunks and user queries into dense numerical vectors (lists of numbers) in a high-dimensional mathematical space. Text chunks with similar meanings end up close together in this vector space, making semantic search fast and accurate.

### 3. What does FAISS do?
**FAISS** (Facebook AI Similarity Search) is a high-performance vector library. 
- **Important Note:** FAISS does **NOT** generate embeddings.
- FAISS only stores vector embeddings and performs fast similarity searches to find which document chunks are mathematically closest to the user's question embedding.

### 4. What does the LLM (Groq API) do?
The **Groq LLM** (`llama-3.3-70b-versatile`) acts as the final reasoning engine.
- It receives the user's question along with the top relevant chunks retrieved by FAISS.
- It formats and synthesizes a clear human-readable answer.
- If the requested information is absent from the document chunks, it explicitly responds that it cannot find the answer in the document.

---

## 🔄 Project Architecture & Flow

```
PDF Document
    │
    ▼
Extract Text (PyPDF)
    │
    ▼
Split into Chunks (Overlap Chunking with Page Metadata)
    │
    ▼
Generate Embeddings (Sentence Transformers: all-MiniLM-L6-v2)
    │
    ▼
Store Vectors (FAISS Index)
    │
User Question ──► Generate Question Embedding ──► Retrieve Top Chunks (FAISS)
                                                       │
                                                       ▼
                                            Send Context + Question to Groq API
                                                       │
                                                       ▼
                                            Display Answer & Page Sources
```

---

## 🚀 Getting Started & Installation

### Prerequisites
- Python 3.9+ installed on your system.
- A free **Groq API key** from [console.groq.com](https://console.groq.com).

### 1. Clone or Download Project
Ensure all files are in your project directory:
```
rag-document-qa/
├── app.py
├── requirements.txt
├── .env.example
└── README.md
```

### 2. Create Virtual Environment
Open your terminal in the project directory:

**Windows:**
```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Create `.env` File
Copy `.env.example` to create `.env`:

**Windows:**
```powershell
copy .env.example .env
```

**macOS/Linux:**
```bash
cp .env.example .env
```

Edit the `.env` file and insert your Groq API key:
```env
GROQ_API_KEY=gsk_your_actual_groq_api_key_here
```

---

## 💻 Running the Application

Execute the following command in your terminal:

```bash
streamlit run app.py
```

The Streamlit web application will launch automatically in your browser at `http://localhost:8501`.

1. Open the sidebar and click **Browse files** to upload a PDF.
2. Click **Process Document** to chunk and index the document.
3. Enter your question in the text input box.
4. Click **Ask Question** to view the AI-generated answer and verified page sources!