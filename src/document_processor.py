"""
document_processor.py - PDF text extraction and semantic chunking for SmartDocs AI.
Handles single and multiple PDF files, extracts page-level text, and produces
LangChain Document chunks with rich metadata (source filename, page number, chunk index).
"""

import os
from typing import List, Dict, Any, Optional
import pymupdf  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentProcessor:
    """
    Extracts text from PDF documents and splits them into chunks
    while preserving page-level and source metadata.
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        """
        Args:
            chunk_size: Target character count per chunk.
            chunk_overlap: Overlap in characters to preserve context across boundaries.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def extract_pages_from_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Extracts raw text and metadata page-by-page from a given PDF file.
        
        Returns:
            List of dicts: [{'text': str, 'source': str, 'page': int}]
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        file_name = os.path.basename(file_path)
        pages_data = []

        doc = pymupdf.open(file_path)
        try:
            for page_index in range(len(doc)):
                page = doc[page_index]
                text = page.get_text("text").strip()
                if text:  # Ignore completely blank pages
                    pages_data.append({
                        "text": text,
                        "source": file_name,
                        "page": page_index + 1  # 1-indexed for human readability
                    })
        finally:
            doc.close()

        return pages_data

    def process_pdf(self, file_path: str) -> List[Document]:
        """
        Loads a PDF and returns a list of LangChain Document chunks with metadata.
        """
        pages_data = self.extract_pages_from_pdf(file_path)
        chunks: List[Document] = []
        global_chunk_idx = 0

        for p_data in pages_data:
            page_text = p_data["text"]
            source = p_data["source"]
            page_num = p_data["page"]

            split_texts = self.text_splitter.split_text(page_text)
            for split_text in split_texts:
                if not split_text.strip():
                    continue
                doc = Document(
                    page_content=split_text,
                    metadata={
                        "source": source,
                        "page": page_num,
                        "chunk_id": global_chunk_idx
                    }
                )
                chunks.append(doc)
                global_chunk_idx += 1

        return chunks

    def process_multiple_pdfs(self, file_paths: List[str]) -> List[Document]:
        """
        Loads multiple PDFs and returns combined chunks with metadata.
        """
        all_chunks: List[Document] = []
        for file_path in file_paths:
            all_chunks.extend(self.process_pdf(file_path))
        return all_chunks


if __name__ == "__main__":
    print("DocumentProcessor module ready.")
