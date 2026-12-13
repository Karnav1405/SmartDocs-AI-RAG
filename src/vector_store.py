"""
vector_store.py - Local vector database manager using ChromaDB and Sentence Transformers.
Computes dense 384-dimensional embeddings and performs semantic similarity search
with metadata filtering and score tracking.
"""

import os
from typing import List, Tuple, Optional
import torch
import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


class VectorStoreManager:
    """
    Manages embedding generation and persistence in ChromaDB.
    """

    def __init__(
        self,
        persist_directory: str = "chroma_db",
        collection_name: str = "smartdocs_collection",
        model_name: str = "all-MiniLM-L6-v2"
    ):
        """
        Args:
            persist_directory: Local folder where ChromaDB stores index files.
            collection_name: Name of the collection in ChromaDB.
            model_name: HuggingFace sentence-transformer model tag.
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.model_name = model_name

        # Auto-detect CUDA GPU acceleration if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        print(f"[VectorStore] Initializing embedding model '{model_name}' on {device.upper()}...")
        self.embedding_function = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": self.device},
            encode_kwargs={"normalize_embeddings": True}  # Enforces cosine similarity
        )

        self._vector_store: Optional[Chroma] = None
        self._initialize_store()

    def _initialize_store(self):
        """Initializes or opens an existing Chroma database with explicit client."""
        os.makedirs(self.persist_directory, exist_ok=True)

        # Explicit persistent client to bypass langchain-chroma version race conditions on Windows
        persistent_client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )

        self._vector_store = Chroma(
            client=persistent_client,
            collection_name=self.collection_name,
            embedding_function=self.embedding_function
        )

    def add_documents(self, documents: List[Document]) -> int:
        """
        Embeds and stores documents in the Chroma vector database.
        Returns the number of documents added.
        """
        if not documents:
            return 0

        # Unique IDs per chunk to avoid duplicate insertion
        ids = [
            f"{doc.metadata.get('source', 'doc')}_p{doc.metadata.get('page', 0)}_c{doc.metadata.get('chunk_id', i)}"
            for i, doc in enumerate(documents)
        ]

        self._vector_store.add_documents(documents=documents, ids=ids)
        return len(documents)

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """
        Performs semantic similarity search for a natural language query.
        Returns top-k most relevant Document chunks.
        """
        return self._vector_store.similarity_search(query, k=k)

    def similarity_search_with_score(self, query: str, k: int = 4) -> List[Tuple[Document, float]]:
        """
        Performs semantic similarity search and returns documents with distance/similarity scores.
        """
        return self._vector_store.similarity_search_with_score(query, k=k)

    def clear(self):
        """Deletes the current collection and reinitializes a clean store."""
        try:
            self._vector_store.delete_collection()
        except Exception:
            pass
        self._initialize_store()

    def count(self) -> int:
        """Returns the number of indexed documents in the collection."""
        return self._vector_store._collection.count()

    def list_sources(self) -> List[str]:
        """Returns the distinct source filenames currently indexed in the collection."""
        res = self._vector_store._collection.get(include=["metadatas"])
        return sorted({m.get("source") for m in res.get("metadatas", []) if m and m.get("source")})

    def delete_document(self, source_filename: str) -> int:
        """Removes every chunk belonging to the given source document.

        Returns the number of chunks actually removed.
        """
        res = self._vector_store._collection.get(where={"source": source_filename})
        ids = res["ids"]
        if ids:
            self._vector_store._collection.delete(ids=ids)
        return len(ids)


if __name__ == "__main__":
    print("VectorStoreManager module ready.")
