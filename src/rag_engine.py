"""
rag_engine.py - Retrieval-Augmented Generation engine for SmartDocs AI.
Connects local Ollama LLMs with ChromaDB semantic search, produces page-grounded citations,
detects unanswerable questions, and supports summarization and cross-paper comparison.
"""

from typing import List, Dict, Any, Optional, Generator
import time

import httpx
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

from src.vector_store import VectorStoreManager


RAG_PROMPT_TEMPLATE = """You are SmartDocs AI, an expert academic document intelligence system.
Your job is to answer the user's question accurately, completely, and strictly using the provided context.

Context from uploaded documents:
---------------------
{context}
---------------------

Instructions:
1. Ground your answer ONLY in the provided context above. Do not fabricate facts or assume information outside this context.
2. For every factual claim you make, explicitly cite the source and page using the format: [Source: <filename>, Page: <page_number>].
3. If the context does not contain sufficient information to answer the question, clearly state:
   "I cannot find sufficient evidence in the uploaded documents to answer this question."
4. Maintain a clear, academic, and well-structured tone with bullet points where appropriate.

Question: {question}

Helpful & Grounded Answer:"""


SUMMARY_PROMPT_TEMPLATE = """You are SmartDocs AI, an expert academic document intelligence system.
Analyze the following document excerpts and generate a clear, comprehensive academic summary.

Document Context:
---------------------
{context}
---------------------

Generate a structured summary covering:
1. Executive Overview / Core Objective
2. Key Methodology & Techniques
3. Major Findings & Results
4. Research Limitations or Conclusions

Format with clear markdown headings and bullet points.

Structured Summary:"""


COMPARISON_PROMPT_TEMPLATE = """You are SmartDocs AI, an expert research intelligence system.
Compare and contrast the findings, methodologies, and conclusions of the two research papers based strictly on the provided context excerpts.

Excerpts from Paper 1 ({doc_a_name}):
---------------------
{doc_a_context}
---------------------

Excerpts from Paper 2 ({doc_b_name}):
---------------------
{doc_b_context}
---------------------

Topic/Focus: {topic}

Provide a comparative analysis with:
1. Shared Goals / Common Ground
2. Key Differences in Methodology & Architecture
3. Performance / Results Comparison
4. Comparative Conclusion & Tradeoffs

Comparative Analysis:"""


class RAGEngine:
    """
    Core RAG orchestrator linking local LLM inference with ChromaDB retrieval.
    """

    def __init__(
        self,
        vector_store: VectorStoreManager,
        model_name: str = "qwen2.5:3b",
        temperature: float = 0.1,
        top_k: int = 4,
        base_url: str = "http://localhost:11434"
    ):
        self.vector_store = vector_store
        self.model_name = model_name
        self.temperature = temperature
        self.top_k = top_k
        self.base_url = base_url

        # Initialize local Ollama chat model.
        # keep_alive keeps the model resident in VRAM between queries so we don't
        # pay a cold 15-30s reload after Ollama's default 5-min idle unload.
        # client_kwargs bounds the HTTP timeout so a stuck request fails fast.
        self.llm = ChatOllama(
            model=self.model_name,
            base_url=self.base_url,
            temperature=self.temperature,
            keep_alive=3600,
            client_kwargs={"timeout": httpx.Timeout(30.0, read=300.0, connect=30.0)},
        )

        self.rag_prompt = PromptTemplate(
            template=RAG_PROMPT_TEMPLATE,
            input_variables=["context", "question"]
        )

        self.summary_prompt = PromptTemplate(
            template=SUMMARY_PROMPT_TEMPLATE,
            input_variables=["context"]
        )

        self.comparison_prompt = PromptTemplate(
            template=COMPARISON_PROMPT_TEMPLATE,
            input_variables=["doc_a_name", "doc_a_context", "doc_b_name", "doc_b_context", "topic"]
        )

        self.output_parser = StrOutputParser()
        self.rag_chain = self.rag_prompt | self.llm | self.output_parser

    def _format_context(self, documents: List[Document]) -> str:
        """
        Formats retrieved documents into a labeled context block.
        """
        if not documents:
            return "No relevant context found."

        context_parts = []
        for i, doc in enumerate(documents, start=1):
            source = doc.metadata.get("source", "Unknown Document")
            page = doc.metadata.get("page", "N/A")
            context_parts.append(
                f"[Document {i} | Source: {source} | Page: {page}]\n{doc.page_content.strip()}"
            )
        return "\n\n".join(context_parts)

    def answer_question(self, question: str, top_k: Optional[int] = None) -> Dict[str, Any]:
        """
        Retrieves relevant passages and generates a grounded response with source citations.
        
        Returns:
            Dict containing:
                - answer (str)
                - sources (List[Dict])
                - retrieved_docs (List[Document])
        """
        k = top_k or self.top_k
        retrieved_docs = self.vector_store.similarity_search(question, k=k)

        context_text = self._format_context(retrieved_docs)
        raw_answer = self.rag_chain.invoke({
            "context": context_text,
            "question": question
        })

        # Extract structured citation metadata for UI display
        sources = []
        for doc in retrieved_docs:
            source_info = {
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", 0),
                "chunk_id": doc.metadata.get("chunk_id", 0),
                "preview": doc.page_content[:180] + "..." if len(doc.page_content) > 180 else doc.page_content
            }
            if source_info not in sources:
                sources.append(source_info)

        return {
            "answer": raw_answer,
            "sources": sources,
            "retrieved_docs": retrieved_docs
        }

    def stream_answer(self, question: str, top_k: Optional[int] = None):
        """
        Streaming variant of answer_question().

        Performs the same retrieval, but yields the LLM answer chunk-by-chunk so a
        UI can render it live instead of blocking until generation completes.

        Yields:
            str text chunks as they are generated by the local LLM.
        """
        k = top_k or self.top_k
        retrieved_docs = self.vector_store.similarity_search(question, k=k)
        context_text = self._format_context(retrieved_docs)

        # Stream the raw LLM messages (prompt -> llm) so tokens arrive as they are
        # generated. The parser chain (self.rag_chain) buffers the whole response,
        # so it must not be used here.
        streaming_chain = self.rag_prompt | self.llm

        # Retry transient failures only while no token has been emitted yet (the
        # model-load / connection phase). Once streaming has started we never
        # restart, so a partial answer is never duplicated.
        attempt = 0
        while True:
            attempt += 1
            emitted_any = False
            try:
                for piece in streaming_chain.stream({
                    "context": context_text,
                    "question": question
                }):
                    chunk = getattr(piece, "content", None)
                    if chunk is None:
                        chunk = piece if isinstance(piece, str) else ""
                    if chunk:
                        emitted_any = True
                        yield chunk
                return  # stream completed cleanly
            except Exception:
                if emitted_any or attempt >= 2:
                    raise  # already sent tokens, or retries exhausted
                time.sleep(1.0)  # brief backoff before a single retry

    def summarize_document(self, source_filename: str, max_chunks: int = 8) -> str:
        """
        Generates an executive academic summary for an uploaded document.
        """
        # Retrieve chunks matching the source document
        all_chunks = self.vector_store.similarity_search(
            f"Key objectives, architecture, experiments, and conclusions of {source_filename}",
            k=max_chunks
        )
        # Filter strictly for this source if multiple docs exist
        filtered_chunks = [d for d in all_chunks if d.metadata.get("source") == source_filename]
        chunks_to_use = filtered_chunks if filtered_chunks else all_chunks

        context_text = self._format_context(chunks_to_use)
        chain = self.summary_prompt | self.llm | self.output_parser
        return chain.invoke({"context": context_text})

    def compare_documents(self, doc_a_name: str, doc_b_name: str, topic: str = "General comparison") -> str:
        """
        Compares two research papers on architecture, methodology, and experimental results.
        """
        docs_a = self.vector_store.similarity_search(f"{topic} in {doc_a_name}", k=4)
        docs_b = self.vector_store.similarity_search(f"{topic} in {doc_b_name}", k=4)

        ctx_a = self._format_context([d for d in docs_a if d.metadata.get("source") == doc_a_name] or docs_a)
        ctx_b = self._format_context([d for d in docs_b if d.metadata.get("source") == doc_b_name] or docs_b)

        chain = self.comparison_prompt | self.llm | self.output_parser
        return chain.invoke({
            "doc_a_name": doc_a_name,
            "doc_a_context": ctx_a,
            "doc_b_name": doc_b_name,
            "doc_b_context": ctx_b,
            "topic": topic
        })


if __name__ == "__main__":
    print("RAGEngine module ready.")
