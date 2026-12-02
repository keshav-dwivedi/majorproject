import os
import sys

# Ensure UTF-8 stdout on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Add current dir to sys.path
sys.path.append(os.path.dirname(__file__))

def test_chunking():
    from app import chunk_text
    sample_pages = [
        {"page": 1, "text": "Python is a high-level programming language. RAG stands for Retrieval Augmented Generation."},
        {"page": 2, "text": "FAISS is a library for efficient similarity search of dense vectors developed by Meta."}
    ]
    chunks = chunk_text(sample_pages, chunk_size=50, chunk_overlap=10)
    assert len(chunks) > 0, "Chunking returned empty list"
    assert chunks[0]["page"] == 1, "Page metadata lost in chunking"
    print("[SUCCESS] Chunking test passed!")

def test_faiss_search():
    from app import chunk_text, create_faiss_index, search_faiss_index, load_embedding_model
    model = load_embedding_model()
    sample_pages = [
        {"page": 1, "text": "Python is an interpreted programming language created by Guido van Rossum."},
        {"page": 2, "text": "FAISS is a vector search library. It stores dense vector embeddings and performs fast similarity search."}
    ]
    chunks = chunk_text(sample_pages, chunk_size=200, chunk_overlap=20)
    index, embeddings = create_faiss_index(chunks, model)
    
    # Search for vector search
    results = search_faiss_index("vector search library", model, index, chunks, top_k=1)
    assert len(results) == 1, "Expected 1 search result"
    assert results[0]["chunk"]["page"] == 2, "FAISS search returned wrong chunk"
    print("[SUCCESS] FAISS vector search test passed!")

if __name__ == "__main__":
    print("Running automated unit tests for RAG App...")
    test_chunking()
    test_faiss_search()
    print("All internal tests passed successfully!")
