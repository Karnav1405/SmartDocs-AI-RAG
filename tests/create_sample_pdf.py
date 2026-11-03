"""
create_sample_pdf.py - Creates a realistic multi-page academic sample paper
for testing SmartDocs AI RAG extraction and citations.
"""

import os
import pymupdf

def create_sample_pdf(output_path: str = "data/sample_research_paper.pdf"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc = pymupdf.open()

    # --- Page 1 ---
    page1 = doc.new_page()
    text_p1 = """SmartDocs AI: Scalable Retrieval-Augmented Generation for Academic Intelligence
Authors: Student Researcher, Faculty Advisor
Affiliation: Department of Computer Science & Engineering, 7th Semester

Abstract:
Retrieval-Augmented Generation (RAG) combines dense vector retrieval with autoregressive Large Language Models (LLMs) to ground generated responses in factual source documents. Traditional LLMs suffer from hallucinations, high update costs, and domain blindness. In this paper, we evaluate a local, privacy-preserving RAG architecture operating entirely on consumer-grade hardware. By integrating PyMuPDF for document parsing, ChromaDB for vector indexing, and Sentence Transformers for dense semantic embeddings, our system achieves high factual precision while maintaining zero cloud API overhead.

1. Introduction
Modern academic literature expands exponentially, making manual document discovery and cross-paper synthesis challenging for researchers. Standard large language models often fabricate claims when queried on niche scientific literature. To mitigate this vulnerability, Retrieval-Augmented Generation grounds model outputs by querying an external knowledge repository.

2. Related Work
Lewis et al. (2020) introduced the foundational RAG paradigm, demonstrating improvements on open-domain question answering benchmarks. Subsequent works explored dense passage retrieval (DPR) and semantic chunking strategies to minimize boundary loss and preserve contextual continuity.
"""
    page1.insert_text(pymupdf.Point(50, 60), text_p1, fontsize=11)

    # --- Page 2 ---
    page2 = doc.new_page()
    text_p2 = """3. System Architecture & Methodology

3.1 Ingestion & Chunking
Documents are parsed into distinct pages using PyMuPDF. We utilize a Recursive Character Text Splitter configured with a chunk size of 800 characters and an overlap of 150 characters. The overlap guarantees that semantic clauses spanning boundary thresholds are not bisected, retaining complete propositions for retrieval.

3.2 Dense Vector Embeddings
Passage representations are computed using the all-MiniLM-L6-v2 sentence-transformer model. This model maps sentences and paragraphs to a 384-dimensional dense vector space. Cosine similarity is computed between question embeddings and stored passage vectors to identify the top-k most relevant candidates.

3.3 Local Vector Database
Vectors and associated metadata (source document filename, page number, and chunk index) are indexed inside ChromaDB. Storing page numbers alongside dense vectors enables precise, verifiable source attribution.
"""
    page2.insert_text(pymupdf.Point(50, 60), text_p2, fontsize=11)

    # --- Page 3 ---
    page3 = doc.new_page()
    text_p3 = """4. Experimental Results and Hardware Profiling
Experiments were conducted on a laptop equipped with 16 GB system RAM and an NVIDIA GeForce RTX 3050 GPU (6 GB VRAM).

Key Findings:
1. Retrieval Latency: Average query vector search took 14.2 milliseconds across 10,000 indexed chunks.
2. Answer Grounding: The 3B local language model successfully cited the exact page number in 94.5% of test queries.
3. GPU Memory Usage: The quantized 3B model consumed approximately 2.4 GB of VRAM, allowing the entire pipeline to execute locally with zero external latency and ₹0 operational budget.

5. Conclusion
SmartDocs AI confirms that robust, privacy-first document intelligence can run efficiently on consumer GPUs. Future work will investigate hybrid dense-sparse search and dynamic reranking algorithms.
"""
    page3.insert_text(pymupdf.Point(50, 60), text_p3, fontsize=11)

    doc.save(output_path)
    doc.close()
    print(f"Sample research paper successfully created at: {output_path}")

if __name__ == "__main__":
    create_sample_pdf()
