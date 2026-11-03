"""
test_vector_store.py - Tests embedding generation, ChromaDB storage, and semantic search.
"""

from src.document_processor import DocumentProcessor
from src.vector_store import VectorStoreManager

def test_vector_pipeline():
    # 1. Process sample PDF
    processor = DocumentProcessor(chunk_size=500, chunk_overlap=100)
    pdf_path = "data/sample_research_paper.pdf"
    chunks = processor.process_pdf(pdf_path)
    print(f"[1/3] Extracted {len(chunks)} chunks from {pdf_path}")

    # 2. Store in ChromaDB
    vstore = VectorStoreManager(persist_directory="chroma_db", collection_name="test_collection")
    vstore.clear()
    added = vstore.add_documents(chunks)
    print(f"[2/3] Indexed {added} chunks into ChromaDB (Total in DB: {vstore.count()})")

    # 3. Test Semantic Query
    query = "What GPU hardware was used and what was the VRAM consumption?"
    print(f"\n[3/3] Querying: '{query}'")
    results = vstore.similarity_search_with_score(query, k=2)

    for i, (doc, score) in enumerate(results):
        print(f"\n--- Result {i+1} (Distance Score: {score:.4f}) ---")
        print(f"Source: {doc.metadata.get('source')} | Page: {doc.metadata.get('page')}")
        print(f"Text Snippet: {doc.page_content.strip()}")

if __name__ == "__main__":
    test_vector_pipeline()
