"""Verification Agent — fast, deterministic faithfulness checking.

Instead of asking an LLM to emit a number (slow on CPU and unreliable), this agent
decomposes the answer into claims (sentences) and checks whether each claim is
grounded in the retrieved context. It reuses models already loaded by the
retrieval pipeline (the BGE cross-encoder reranker if available, otherwise the
BGE embedder), so it adds essentially zero memory and runs in well under a second.

This is a RAGAS-style faithfulness approximation: faithfulness = fraction of the
answer's claims that are supported by the retrieved sources.
"""

import re
import numpy as np
from typing import Dict, List, Optional


_REFUSAL_MARKERS = (
    "don't have enough information",
    "do not have enough information",
    "not enough information",
    "cannot answer",
)


def _split_sentences(text: str) -> List[str]:
    """Lightweight sentence splitter (no extra deps)."""
    text = re.sub(r"\[Source\s*\d+\]", " ", text)  # drop citation markers
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 12]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class VerificationAgent:
    """Checks whether generated answers are grounded in retrieved sources."""

    def __init__(self, embedder=None, reranker=None, model_name: str = None):
        """
        Args:
            embedder:  an Embedder (BGE) used for cosine-similarity grounding.
            reranker:  an optional CrossEncoder (BGE-reranker) for stronger
                       claim-vs-context relevance scoring.
            model_name: ignored; kept for backward compatibility.
        """
        self.embedder = embedder
        self.reranker = reranker
        mode = "reranker" if reranker is not None else (
            "embedding" if embedder is not None else "lexical")
        print(f"[*] Verification agent ready (grounding mode: {mode})")

    # ------------------------------------------------------------------ #
    def verify(self, answer: str, context_chunks: List[Dict],
               threshold: float = 0.5) -> Dict:
        """Return a faithfulness score in [0,1] and a pass/fail decision."""
        answer = (answer or "").strip()

        # An honest refusal is faithful by definition.
        if any(m in answer.lower() for m in _REFUSAL_MARKERS):
            return self._result(1.0, threshold, answer, [], refused=True)

        claims = _split_sentences(answer)
        if not claims:
            return self._result(0.0, threshold, answer, [])

        contexts = [c["text"] for c in context_chunks if c.get("text")]
        if not contexts:
            return self._result(0.0, threshold, answer, claims)

        per_claim = self._score_claims(claims, contexts)
        score = float(np.mean(per_claim))
        return self._result(score, threshold, answer, claims, per_claim=per_claim)

    # ------------------------------------------------------------------ #
    def _score_claims(self, claims: List[str], contexts: List[str]) -> np.ndarray:
        """Per-claim grounding score in [0,1] (max support over contexts)."""
        if self.reranker is not None:
            # Cross-encoder relevance of each claim against each context chunk.
            pairs, idx = [], []
            for ci, claim in enumerate(claims):
                for ctx in contexts:
                    pairs.append((claim, ctx))
                    idx.append(ci)
            raw = np.asarray(self.reranker.predict(pairs), dtype=np.float32)
            scores = _sigmoid(raw)
            per_claim = np.zeros(len(claims), dtype=np.float32)
            idx = np.asarray(idx)
            for ci in range(len(claims)):
                per_claim[ci] = scores[idx == ci].max()
            return per_claim

        if self.embedder is not None:
            claim_emb = self.embedder.embed(claims)          # normalized
            ctx_emb = self.embedder.embed(contexts)          # normalized
            sims = claim_emb @ ctx_emb.T                      # cosine
            # Map cosine (~0.3..0.9 for related telecom text) to [0,1].
            return np.clip((sims.max(axis=1) - 0.3) / 0.5, 0.0, 1.0)

        # Lexical fallback: token-overlap recall of each claim against context.
        joined = " ".join(contexts).lower()
        ctx_tokens = set(re.findall(r"[a-z0-9]+", joined))
        per_claim = []
        for claim in claims:
            toks = set(re.findall(r"[a-z0-9]+", claim.lower()))
            toks = {t for t in toks if len(t) > 2}
            per_claim.append(len(toks & ctx_tokens) / max(1, len(toks)))
        return np.asarray(per_claim, dtype=np.float32)

    # ------------------------------------------------------------------ #
    def _result(self, score: float, threshold: float, answer: str,
                claims: List[str], per_claim=None, refused: bool = False) -> Dict:
        grounded = int(np.sum(np.asarray(per_claim) >= 0.5)) if per_claim is not None else 0
        return {
            "score": round(float(score), 4),
            "is_faithful": score >= threshold,
            "needs_retrieval": score < threshold,
            "num_claims": len(claims),
            "grounded_claims": grounded,
            "refused": refused,
            "has_citation": bool(re.search(r"\[Source\s*\d+\]", answer)),
        }
