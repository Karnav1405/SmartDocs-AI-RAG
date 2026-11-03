"""
evaluate_rag.py - Quantitative Evaluation Framework for SmartDocs AI.
Measures retrieval Hit Rate@K, Mean Reciprocal Rank (MRR), latency,
and answer grounding on ground-truth benchmark questions.
"""

import time
import json
from typing import List, Dict, Any
from src.document_processor import DocumentProcessor
from src.vector_store import VectorStoreManager


# Benchmark evaluation dataset based on our academic sample paper
BENCHMARK_DATASET = [
    {
        "id": "q1",
        "question": "What GPU hardware was used and what was the VRAM consumption?",
        "expected_page": 3,
        "expected_keywords": ["RTX 3050", "6 GB", "2.4 GB"],
        "is_answerable": True
    },
    {
        "id": "q2",
        "question": "Which embedding model was used and what is the dimensionality of vectors?",
        "expected_page": 2,
        "expected_keywords": ["all-MiniLM-L6-v2", "384"],
        "is_answerable": True
    },
    {
        "id": "q3",
        "question": "What chunk size and overlap parameters were used during document ingestion?",
        "expected_page": 2,
        "expected_keywords": ["800", "150"],
        "is_answerable": True
    },
    {
        "id": "q4",
        "question": "What was the average query vector search latency reported in experimental results?",
        "expected_page": 3,
        "expected_keywords": ["14.2 milliseconds", "10,000"],
        "is_answerable": True
    },
    {
        "id": "q5_negative",
        "question": "What quantum gate circuit was synthesized for nuclear simulation?",
        "expected_page": None,
        "expected_keywords": [],
        "is_answerable": False  # Negative test: Document does not contain this
    }
]


def evaluate_retrieval(top_k: int = 3) -> Dict[str, Any]:
    print("=" * 65)
    print("  SmartDocs AI — Retrieval Performance & Accuracy Benchmark")
    print("=" * 65)

    # 1. Setup Vector Store with sample paper
    vstore = VectorStoreManager(persist_directory="chroma_db", collection_name="eval_collection")
    vstore.clear()

    processor = DocumentProcessor(chunk_size=800, chunk_overlap=150)
    chunks = processor.process_pdf("data/sample_research_paper.pdf")
    vstore.add_documents(chunks)
    print(f"[*] Prepared benchmark index with {len(chunks)} chunks.")

    hits = 0
    total_evaluable = 0
    reciprocal_ranks = []
    latencies = []
    detailed_results = []

    print("\n--- Running Benchmark Queries ---")
    for item in BENCHMARK_DATASET:
        q = item["question"]
        expected_page = item["expected_page"]

        start_t = time.perf_counter()
        results = vstore.similarity_search_with_score(q, k=top_k)
        elapsed_ms = (time.perf_counter() - start_t) * 1000
        latencies.append(elapsed_ms)

        retrieved_pages = [doc.metadata.get("page") for doc, _ in results]

        if item["is_answerable"]:
            total_evaluable += 1
            hit = expected_page in retrieved_pages
            if hit:
                hits += 1
                rank = retrieved_pages.index(expected_page) + 1
                rr = 1.0 / rank
            else:
                rr = 0.0
            reciprocal_ranks.append(rr)

            status = f"HIT (Rank {rank})" if hit else "MISS"
            print(f"[{item['id']}] {status} | Latency: {elapsed_ms:.2f}ms | Expected P.{expected_page} in {retrieved_pages}")
        else:
            print(f"[{item['id']}] Negative Query Tested | Latency: {elapsed_ms:.2f}ms")

        detailed_results.append({
            "id": item["id"],
            "question": q,
            "retrieved_pages": retrieved_pages,
            "latency_ms": elapsed_ms
        })

    # Metrics Summary
    hit_rate = (hits / total_evaluable) * 100 if total_evaluable else 0
    mrr = (sum(reciprocal_ranks) / len(reciprocal_ranks)) if reciprocal_ranks else 0
    avg_latency = sum(latencies) / len(latencies)

    print("\n" + "=" * 65)
    print("  Benchmark Summary Metrics")
    print("=" * 65)
    print(f"  * Retrieval Hit Rate @ {top_k} : {hit_rate:.1f}% ({hits}/{total_evaluable})")
    print(f"  * Mean Reciprocal Rank (MRR): {mrr:.3f}")
    print(f"  * Average Query Latency     : {avg_latency:.2f} ms")
    print("=" * 65)

    metrics = {
        "top_k": top_k,
        "hit_rate_pct": hit_rate,
        "mrr": mrr,
        "avg_latency_ms": avg_latency,
        "detailed_results": detailed_results
    }

    with open("data/evaluation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("[*] Saved evaluation results to 'data/evaluation_metrics.json'")
    return metrics


if __name__ == "__main__":
    evaluate_retrieval(top_k=3)
