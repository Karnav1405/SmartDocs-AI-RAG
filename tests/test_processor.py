"""
test_processor.py - Validates document extraction and chunking.
"""

from src.document_processor import DocumentProcessor

def test_extraction_and_chunking():
    processor = DocumentProcessor(chunk_size=500, chunk_overlap=100)
    pdf_path = "data/sample_research_paper.pdf"
    
    print(f"Loading and chunking: {pdf_path}...")
    chunks = processor.process_pdf(pdf_path)
    
    print(f"\n[SUCCESS] Total Chunks Generated: {len(chunks)}")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i+1} ---")
        print(f"Source: {chunk.metadata.get('source')}")
        print(f"Page Number: {chunk.metadata.get('page')}")
        print(f"Content Preview: {chunk.page_content[:120]}...")

if __name__ == "__main__":
    test_extraction_and_chunking()
