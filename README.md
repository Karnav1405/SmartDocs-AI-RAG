# SmartDocs AI: A Retrieval-Augmented Generation System for Research Intelligence

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Ollama](https://img.shields.io/badge/Local%20LLM-Ollama-black.svg)](https://ollama.com/)
[![Vector DB](https://img.shields.io/badge/Vector%20DB-ChromaDB-orange.svg)](https://www.trychroma.com/)
[![Budget](https://img.shields.io/badge/Budget-%E2%82%B90%20(100%25%20Free%20%26%20Local)-green.svg)]()

> **Major Project (7th Semester B.Tech CSE - AI/ML)**  
> **Student:** Solo Researcher  
> **Hardware Target:** Consumer GPUs (e.g., NVIDIA RTX 3050 6GB / 16GB RAM)

---

## 📌 Abstract
**SmartDocs AI** is an end-to-end, privacy-preserving document intelligence application designed for academic researchers, students, and engineers. The system parses multi-page PDF documents (research papers, reports, notes), generates dense semantic embeddings, indexes them into a persistent local vector database (**ChromaDB**), and leverages a local Large Language Model (**Llama 3 / Qwen 2.5 3B+**) via **Ollama** to synthesize answers grounded strictly in retrieved evidence.

Crucially, every answer is attributed with **exact document name and page number citations**, preventing hallucinations and making research synthesis verifiable.

---

## 🏗️ System Architecture

```text
[ User Uploads PDF(s) ]
         │
         ▼
[ PyMuPDF Text Extraction ] ────> Extracts text & page metadata (1-indexed)
         │
         ▼
[ Recursive Character Splitting ] ─> (Chunk size: 800, Overlap: 150)
         │
         ▼
[ Sentence Transformers ] ─────> 384-dimensional dense vectors (all-MiniLM-L6-v2)
         │
         ▼
[ ChromaDB Vector Store ] ─────> Persistent local storage with cosine similarity
         ▲
         │ (Top-K Semantic Search)
[ User Natural Language Query ]
         │
         ▼
[ Grounded RAG Prompt ] ───────> Formatted Context + Strict Anti-Hallucination Guardrails
         │
         ▼
[ Local LLM (Ollama) ] ────────> Qwen 2.5 3B / Llama 3.2 3B (Runs on GPU)
         │
         ▼
[ Streamlit Web UI ] ──────────> Answer + Interactive Page Citations + Inspector
```

---

## ✨ Key Features
1. **Verifiable Page Citations**: Every claim is cited with `[Source: document.pdf, Page: N]`.
2. **Real-Time Streaming**: Token-by-token live streaming responses with automatic connection-drop fallback.
3. **Premium Dark SaaS Workspace**: Three-column split interface featuring document management, chat, and an interactive evidence inspector.
4. **Multi-Document Support & Per-Document Deletion**: Ingest and manage multiple research papers simultaneously.
5. **Paper Summarization**: Automated extraction of objectives, methodology, key findings, and conclusions.
6. **Cross-Paper Comparison**: Side-by-side comparative analysis of multiple research papers.
7. **Vector DB Inspector**: Real-time examination of raw chunk embeddings, metadata, and cosine similarity score tiers.
8. **100% Free & Local (₹0 Cost)**: Zero external API keys needed. Runs entirely offline on consumer GPUs.

---

## 🚀 Quickstart Guide

### 1. Prerequisites
- **Python 3.11+** installed
- **Ollama** installed ([https://ollama.com](https://ollama.com))
- Pull the local model:
  ```powershell
  ollama run qwen2.5:3b
  ```

### 2. Clone & Setup Virtual Environment
```powershell
cd "c:\D_Drive\Study\7Th Sem\Sem Project\SmartDocs AI"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Run Benchmark / Evaluation Test
```powershell
python -m tests.evaluate_rag
```
Expected output:
* **Hit Rate @ 3:** 100.0%
* **Mean Reciprocal Rank (MRR):** 1.000
* **Average Latency:** ~15 ms

### 4. Launch the Streamlit Web Application
```powershell
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📊 Benchmark & Evaluation Results

Tested on an **NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM)** and **16 GB RAM**:

| Metric | Measured Value | Standard Target | Status |
| :--- | :---: | :---: | :---: |
| **Retrieval Hit Rate @ 3** | **100.0%** | > 85% | ✅ Exceeded |
| **Mean Reciprocal Rank (MRR)** | **1.000** | > 0.70 | ✅ Optimal |
| **Average Query Latency** | **15.4 ms** | < 100 ms | ⚡ Real-Time |
| **LLM VRAM Footprint** | **~2.4 GB** | < 5.0 GB | 💻 Fits 6GB GPU |
| **Cloud API Cost** | **₹0.00** | Budget ₹0 | 🎯 Target Met |

---

## 📁 Repository Structure
```text
SmartDocs AI/
├── app.py                      # Main Streamlit web application
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation & presentation guide
├── .gitignore                  # Git exclusions (venv, db, caches)
├── data/
│   ├── sample_research_paper.pdf  # Generated benchmark paper
│   └── evaluation_metrics.json    # Quantitative test outputs
├── src/
│   ├── __init__.py
│   ├── document_processor.py   # PyMuPDF extraction & recursive chunking
│   ├── vector_store.py         # ChromaDB & Sentence Transformer embeddings
│   └── rag_engine.py           # LangChain + Ollama orchestration & prompts
└── tests/
    ├── create_sample_pdf.py    # Synthetic research paper generator
    ├── test_processor.py       # Ingestion unit test
    ├── test_vector_store.py    # Embedding & semantic search test
    └── evaluate_rag.py         # Quantitative evaluation benchmark suite
```

---

## 🎓 Viva & Interview Preparation (FAQ)

### Q1: Why did you choose RAG instead of Fine-Tuning?
> **Answer:** Fine-tuning modifies internal weights to adapt language style or domain vocabulary, but it does **not** solve hallucinations, cannot cite specific pages reliably, and requires costly retraining every time a new document is added. RAG decouples knowledge storage from the LLM, allowing dynamic indexing of new PDFs in milliseconds with exact page citations and zero fine-tuning costs.

### Q2: Why ChromaDB and Sentence Transformers (`all-MiniLM-L6-v2`)?
> **Answer:** `all-MiniLM-L6-v2` produces compact 384-dimensional embeddings with state-of-the-art semantic representation speed. ChromaDB is serverless, embeds directly inside Python, and persists to local disk via SQLite + DuckDB/HNSW indexing, eliminating external database infrastructure overhead.

### Q3: Why chunk overlap (150 chars)?
> **Answer:** Splitting text strictly at arbitrary character limits breaks sentences and clauses in half. Overlapping chunks ensures boundary continuity, preserving semantic context across split points.
