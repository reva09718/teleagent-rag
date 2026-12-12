"""FAISS index builder for RAG retrieval."""

import os
import json
import faiss
import numpy as np
from typing import List, Dict, Optional

from .keyword_index import KeywordIndex, chunk_id


def build_faiss_index(embeddings: np.ndarray, index_type: str = "Flat") -> faiss.Index:
    """Build a FAISS index from embeddings."""
    dim = embeddings.shape[1]

    if index_type == "IVFFlat":
        nlist = min(100, max(1, embeddings.shape[0] // 10))
        quantizer = faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist)
        index.train(embeddings)
        index.add(embeddings)
    else:
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)

    return index


def save_index(index: faiss.Index, path: str):
    """Save FAISS index to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    faiss.write_index(index, path)


def load_index(path: str) -> faiss.Index:
    """Load FAISS index from disk."""
    return faiss.read_index(path)


def search_index(index: faiss.Index, query_embedding: np.ndarray,
                 k: int = 5) -> tuple:
    """Search index for top-k nearest neighbors."""
    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)
    distances, indices = index.search(query_embedding.astype(np.float32), k)
    return distances[0], indices[0]


class VectorStore:
    """FAISS-based vector store with metadata."""

    def __init__(self, index_path: str, metadata_path: str):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict] = []
        self.keyword_index: Optional[KeywordIndex] = None

    def build(self, embeddings: np.ndarray, chunks: List[Dict], index_type: str = "Flat"):
        """Build index from embeddings and chunk metadata."""
        self.index = build_faiss_index(embeddings, index_type)
        self._prepare_metadata(chunks)
        save_index(self.index, self.index_path)
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    def load(self):
        """Load index and metadata from disk."""
        self.index = load_index(self.index_path)
        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            self._prepare_metadata(json.load(f))

    def _prepare_metadata(self, chunks: List[Dict]):
        # Older indexes have no stored IDs. Derive the same IDs when loading them.
        self.metadata = [dict(chunk, chunk_id=chunk_id(chunk)) for chunk in chunks]
        self.keyword_index = None
        try:
            self.keyword_index = KeywordIndex(self.metadata)
        except (MemoryError, OverflowError) as exc:
            print(f"[!] Keyword index unavailable; using FAISS: {exc}")

    def search_keywords(self, query: str, k: int = 20) -> List[Dict]:
        if self.keyword_index is None:
            return []
        return [
            dict(self.metadata[index], index=index)
            for index in self.keyword_index.search(query, k)
        ]

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict]:
        """Search and return chunks with scores."""
        if self.index is None:
            raise RuntimeError("Index not loaded. Call build() or load() first.")

        distances, indices = search_index(self.index, query_embedding, k)
        results = []
        for dist, idx in zip(distances, indices):
            if 0 <= idx < len(self.metadata):
                result = self.metadata[idx].copy()
                result['distance'] = float(dist)
                result['index'] = int(idx)
                results.append(result)
        return results
