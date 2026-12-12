"""Hybrid FAISS and BM25 retrieval with a bounded reranking shortlist."""

import re

import numpy as np
import torch
from typing import Dict, List, Optional

from ..ingestion.embedder import Embedder
from ..ingestion.indexer import VectorStore
from ..ingestion.keyword_index import chunk_id
from ..router.nn_router import NNRouter, load_router


class RetrievalAgent:
    """Retrieve and rerank passages from the local spec corpus."""

    _RERANK_LIMIT = 20
    _CATEGORY_DOC_HINTS = {
        "rrc": ("138331", "138300", "138304"),
        "oran": (),  # No O-RAN specs in the current index.
        "optimization": ("138300", "138321", "138211", "138214"),
        "general": (),
    }

    def __init__(self, embedder: Embedder, vector_store: VectorStore,
                 router_path: Optional[str] = None,
                 categories: Optional[List[str]] = None,
                 use_reranker: bool = False,
                 reranker_device: Optional[str] = None,
                 candidate_k: int = 20):
        self.embedder = embedder
        self.vector_store = vector_store
        self.router = None
        self.reranker = None
        self.candidate_k = max(1, min(candidate_k, self._RERANK_LIMIT))
        self.categories = categories or ["rrc", "oran", "optimization", "general"]

        if router_path:
            try:
                model = NNRouter(input_dim=embedder.dim, hidden_dim=256,
                                 num_categories=len(self.categories))
                self.router = load_router(model, router_path)
            except (FileNotFoundError, RuntimeError) as exc:
                print(f"[!] Router unavailable; using hybrid rank order: {exc}")

        if use_reranker:
            if reranker_device is None:
                reranker_device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                from sentence_transformers import CrossEncoder

                print(f"[*] Loading BGE-Reranker on {reranker_device.upper()}...")
                model_kwargs = {"torch_dtype": torch.float16} if reranker_device.startswith("cuda") else {}
                # Read logits explicitly so the relevance gate applies sigmoid exactly once.
                self.reranker = CrossEncoder(
                    "BAAI/bge-reranker-v2-m3", max_length=512, device=reranker_device,
                    activation_fn=torch.nn.Identity(), model_kwargs=model_kwargs,
                )
                print("[*] BGE-Reranker loaded")
            except Exception as exc:
                self.reranker = None
                print(f"[!] Reranker failed to load: {exc}")

    @staticmethod
    def _fuse(*rankings: List[Dict]) -> List[Dict]:
        """Merge rankings with equal-weight reciprocal rank fusion (k=60)."""
        chunks, scores = {}, {}
        for ranking in rankings:
            seen = set()
            for rank, chunk in enumerate(ranking, start=1):
                identity = chunk_id(chunk)
                if identity in seen:
                    continue
                seen.add(identity)
                chunks.setdefault(identity, chunk)
                scores[identity] = scores.get(identity, 0.0) + 1 / (60 + rank)
        return [chunks[identity] for identity in sorted(scores, key=scores.get, reverse=True)]

    @classmethod
    def _shortlist(cls, ranked: List[Dict], hints: tuple) -> List[Dict]:
        if not hints:
            return ranked[:cls._RERANK_LIMIT]

        first = ranked[:15]
        remaining = ranked[15:]
        preferred = [
            chunk for chunk in remaining
            if any(hint in chunk.get("doc", "") for hint in hints)
        ][:5]
        selected = {chunk_id(chunk) for chunk in preferred}
        fillers = [chunk for chunk in remaining if chunk_id(chunk) not in selected]
        return (first + preferred + fillers)[:cls._RERANK_LIMIT]

    def find_abbreviation(self, abbreviation: str, expansion: str) -> Optional[Dict]:
        """Find a source that explicitly pairs an abbreviation with its expansion."""
        term = re.escape(abbreviation)
        full = r"\s+".join(re.escape(word) for word in expansion.split())
        row = re.compile(rf"^[ \t]*({term})\s+({full})[ \t]*\r?$", re.I | re.M)
        inline = re.compile(rf"(?<!\w)({full})\s*\(\s*({term})\s*\)", re.I)
        fallback = None
        for chunk in self.vector_store.search_keywords(f"{abbreviation} {expansion}", k=20):
            match = row.search(chunk["text"])
            if match:
                return dict(chunk, text=" ".join(match[0].split()), abbreviation=match[1])
            if fallback is None and (match := inline.search(chunk["text"])):
                fallback = dict(chunk, text=" ".join(match[0].split()), abbreviation=match[2])
        return fallback

    def retrieve(self, query: str, top_k: int = 5, *,
                 keyword_query: Optional[str] = None, broaden: bool = False,
                 mode: str = "hybrid", routing: str = "shortlist") -> List[Dict]:
        """Retrieve using hybrid, dense, or keyword mode with the same rerank budget.

        The "hard" and "off" routing options support comparisons with the
        previous category filter and with plain rank order.
        """
        if mode not in {"hybrid", "dense", "keyword"}:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        if routing not in {"shortlist", "hard", "off"}:
            raise ValueError(f"Unknown routing policy: {routing}")
        if top_k <= 0:
            return []

        # A wider search expands the input pool, while reranking stays bounded.
        pool_size = self.candidate_k + (self._RERANK_LIMIT if broaden else 0)
        query_embedding = None
        dense = []
        if mode != "keyword":
            query_embedding = self.embedder.embed_query(query)
            dense = self.vector_store.search(query_embedding, k=pool_size)

        keyword = []
        if mode != "dense":
            keyword = self.vector_store.search_keywords(
                query if keyword_query is None else keyword_query, k=pool_size
            )

        category, confidence = None, 0.0
        hints = ()
        if self.router is not None and query_embedding is not None and not broaden and routing != "off":
            probabilities = self.router.predict_proba(query_embedding)
            category_index = int(np.argmax(probabilities))
            category = self.categories[category_index]
            confidence = float(probabilities[category_index])
            if confidence > 0.70:
                hints = self._CATEGORY_DOC_HINTS.get(category, ())

        if routing == "hard" and hints:
            # Match the previous dense category filter for evaluation.
            filtered = [chunk for chunk in dense if any(h in chunk.get("doc", "") for h in hints)]
            if len(filtered) >= top_k:
                dense = filtered

        ranked = self._fuse(dense, keyword)
        results = [chunk.copy() for chunk in self._shortlist(
            ranked, hints if routing == "shortlist" else ()
        )]
        if self.reranker is not None and results:
            passages = [(query, chunk["text"]) for chunk in results]
            scores = np.asarray(self.reranker.predict(passages)).reshape(-1)
            for chunk, score in zip(results, scores):
                if np.isfinite(score):
                    relevance = float(1 / (1 + np.exp(-np.clip(float(score), -80, 80))))
                    chunk.update(rerank_score=relevance, relevance=relevance)
            results.sort(key=lambda chunk: chunk.get("relevance", -1.0), reverse=True)

        for rank, chunk in enumerate(results[:top_k], start=1):
            chunk.update(rank=rank, predicted_category=category, router_confidence=confidence)
        return results[:top_k]

    def max_relevance(self, chunks: List[Dict], default: Optional[float] = 0.0) -> Optional[float]:
        """Highest normalized reranker score, or default when nothing was scored."""
        return max((chunk["relevance"] for chunk in chunks if "relevance" in chunk),
                   default=default)
