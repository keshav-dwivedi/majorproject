import os
import streamlit as st
import pypdf
import faiss  
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ------------------------------------------------------------------------------
# 1. Model Loading (Cached so it loads once)
# ------------------------------------------------------------------------------
@st.cache_resource
def load_embedding_model():
    """Load and cache the SentenceTransformer model for generating embeddings."""
    return SentenceTransformer("all-MiniLM-L6-v2")


# ------------------------------------------------------------------------------
# 2. Text Extraction
# ------------------------------------------------------------------------------
def extract_text_from_pdf(pdf_file) -> list[dict]:
    """
    Extracts text from each page of the uploaded PDF file.
    Returns a list of dictionaries with page numbers and extracted text.
    """
    reader = pypdf.PdfReader(pdf_file)
    pages_data = []
    
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages_data.append({
                "page": page_num,
                "text": text
            })
            
    return pages_data


# ------------------------------------------------------------------------------
# 3. Text Chunking
# ------------------------------------------------------------------------------
def chunk_text(pages_data: list[dict], chunk_size: int = 500, chunk_overlap: int = 100) -> list[dict]:
    """
    Splits page text into smaller, overlapping chunks while retaining page numbers.
    """
    chunks = []
    for page_info in pages_data:
        page_num = page_info["page"]
        text = page_info["text"]
        
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = start + chunk_size
            chunk_str = text[start:end]
            
            chunks.append({
                "text": chunk_str,
                "page": page_num
            })
            
            start += (chunk_size - chunk_overlap)
            
    return chunks


# ------------------------------------------------------------------------------
# 4. Vector Store & Search (FAISS + Sentence Transformers)
# ------------------------------------------------------------------------------
def create_faiss_index(chunks: list[dict], model: SentenceTransformer):
    """
    Generates embeddings using Sentence Transformers and stores them in a FAISS index.
    Returns the FAISS index and the normalized embeddings array.
    """
    texts = [chunk["text"] for chunk in chunks]
    # Sentence Transformers generates vector embeddings for each chunk
    embeddings = model.encode(texts, convert_to_numpy=True).astype("float32")
    
    # Normalize vectors for Cosine Similarity search with FAISS
    faiss.normalize_L2(embeddings)
    
    # Create FAISS IndexFlatIP (Inner Product on normalized vectors = Cosine Similarity)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    
    return index, embeddings


def search_faiss_index(query: str, model: SentenceTransformer, index: faiss.Index, chunks: list[dict], top_k: int = 3) -> list[dict]:
    """
    Searches the FAISS index for the top_k chunks most similar to the query.
    """
    # Generate query embedding using Sentence Transformers
    query_vector = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(query_vector)
    
    # Search FAISS index for nearest neighbors
    scores, indices = index.search(query_vector, top_k)
    
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if 0 <= idx < len(chunks):
            results.append({
                "chunk": chunks[idx],
                "score": float(score)
            })
            
    return results


# ------------------------------------------------------------------------------
# 5. Answer Generation (Groq LLM)
# ------------------------------------------------------------------------------
def generate_answer(query: str, retrieved_results: list[dict]) -> str:
    """
    Uses the Groq API to generate an answer based ONLY on the retrieved document context.
    Includes model fallback to ensure compatibility across different Groq API keys.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "⚠️ Error: GROQ_API_KEY is not set in your `.env` file. Please configure it to ask questions."
    
    # Prepare context string from retrieved chunks with page numbers
    context_blocks = [
        f"[Source: Page {item['chunk']['page']}]\n{item['chunk']['text']}"
        for item in retrieved_results
    ]
    context_str = "\n\n---\n\n".join(context_blocks)
    
    prompt = f"""You are a helpful AI document assistant. Answer the user's question using ONLY the provided document context below.

Strict Guidelines:
1. Rely ONLY on the information present in the context below. Do NOT assume, extrapolate, or use external knowledge.
2. If the answer is NOT present or cannot be clearly deduced from the document context, clearly state: "I could not find the answer in the uploaded document."
3. Keep your response clear, accurate, and concise.

Context:
{context_str}

Question:
{query}

Answer:"""

    # List of candidate models in priority order
    candidate_models = [
        "qwen/qwen3.8-27b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b"
    ]
    
    client = Groq(api_key=api_key)
    last_error = None
    
    for model_name in candidate_models:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            return response.choices[0].message.content
        except Exception as e:
            last_error = e
            # If model is not found, continue to try the next model in the candidate list
            if "model_not_found" in str(e) or "404" in str(e):
                continue
            else:
                return f"⚠️ Error communicating with Groq API: {str(e)}"
                
    return f"⚠️ Error communicating with Groq API: {str(last_error)}"



# ------------------------------------------------------------------------------
# 6. Streamlit User Interface
# ------------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="RAG",
        page_icon="📄",
        layout="wide"
    )
    st.title("Q&A RAG")
    st.markdown("Upload a PDF document and ask questions about its content using RAG (Retrieval-Augmented Generation).")
    st.divider()

    # Load SentenceTransformer model
    embedding_model = load_embedding_model()

    # Sidebar: Document Upload & Processing
    with st.sidebar:
        st.header("1. Upload Document")
        uploaded_file = st.file_uploader("Upload your PDF file", type=["pdf"])
        
        if uploaded_file is not None:
            # Check if this file has already been processed in session state
            if "file_name" not in st.session_state or st.session_state.file_name != uploaded_file.name:
                if st.button("Process Document", type="primary"):
                    with st.spinner("Processing PDF, extracting text, and creating FAISS index..."):
                        # Step 1: Extract Text
                        pages_data = extract_text_from_pdf(uploaded_file)
                        
                        if not pages_data:
                            st.error("No readable text found in the uploaded PDF file.")
                        else:
                            # Step 2: Split text into chunks
                            chunks = chunk_text(pages_data, chunk_size=500, chunk_overlap=100)
                            
                            # Step 3 & 4: Embed with SentenceTransformers and index with FAISS
                            faiss_index, _ = create_faiss_index(chunks, embedding_model)
                            
                            # Save state
                            st.session_state.chunks = chunks
                            st.session_state.faiss_index = faiss_index
                            st.session_state.file_name = uploaded_file.name
                            st.session_state.page_count = len(pages_data)
                            
                            st.success(f"Successfully processed **{uploaded_file.name}**!")
            else:
                st.success(f"**{uploaded_file.name}** is loaded and ready.")
                st.info(f"📄 Total Pages: {st.session_state.page_count} | 🧩 Total Chunks: {len(st.session_state.chunks)}")

    # Main Area: Q&A Interface
    st.header("2. Ask a Question")
    
    if "faiss_index" not in st.session_state or st.session_state.faiss_index is None:
        st.info("👈 Please upload and process a PDF document in the sidebar to get started.")
    else:
        question = st.text_input(
            "Enter your question about the document:",
            placeholder="e.g., What is the main objective of this document?"
        )
        
        if st.button("Ask Question", type="primary"):
            if not question.strip():
                st.warning("Please enter a question before clicking Ask.")
            else:
                with st.spinner("Searching document and generating answer..."):
                    # Step 5 & 6: Search FAISS for top relevant chunks
                    results = search_faiss_index(
                        query=question,
                        model=embedding_model,
                        index=st.session_state.faiss_index,
                        chunks=st.session_state.chunks,
                        top_k=3
                    )
                    
                    # Step 7 & 8: Generate answer using Groq LLM
                    answer = generate_answer(question, results)
                    
                    # Step 9: Display Answer
                    st.subheader("💡 Answer")
                    st.markdown(answer)
                    
                    # Step 10: Display Retrieved Sources & Page Numbers
                    st.divider()
                    st.subheader("📚 Retrieved Sources & Page Context")
                    for i, res in enumerate(results, start=1):
                        page_num = res["chunk"]["page"]
                        snippet = res["chunk"]["text"]
                        score = res["score"]
                        
                        with st.expander(f"Source {i} - Page {page_num} (Relevance Score: {score:.2f})"):
                            st.write(snippet)


if __name__ == "__main__":
    main()
