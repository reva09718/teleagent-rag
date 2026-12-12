"""Claim-level NLI and similarity-based verification."""

import re
import numpy as np
from typing import Dict, List

from ..ingestion.keyword_index import chunk_id


_REFUSAL_MARKERS = (
    "don't have enough information",
    "do not have enough information",
    "not enough information",
    "cannot answer",
)
_CITATION = re.compile(r"\[Source\s*(\d+)\]", re.IGNORECASE)
_NLI_LABELS = {"entailment": "supported", "contradiction": "contradicted",
               "neutral": "neutral"}


def _split_sentences(text: str) -> List[str]:
    """Lightweight sentence splitter for the original similarity baseline."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", _CITATION.sub(" ", text))
    return [part.strip() for part in parts if len(part.strip()) > 12]


def _cited_claims(answer):
    """Split the draft into claims while keeping citations with each claim."""
    claims = []
    for line in answer.splitlines():
        line = re.sub(r"\*\*|__|\x60", "", line.strip())
        line = re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)", "", line)
        if not line or line.startswith("#") or line.endswith(":"):
            continue
        # Models sometimes put the citation after the sentence's period.
        line = re.sub(r"([.!?])\s+((?:\[Source\s*\d+\]\s*)+)", r" \2\1 ", line,
                      flags=re.IGNORECASE)
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            citations = [int(number) for number in _CITATION.findall(sentence)]
            text = re.sub(r"\s+([.!?])", r"\1", _CITATION.sub("", sentence)).strip()
            if len(text.split()) >= 2:
                claims.append((text, citations))
    return claims


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


class VerificationAgent:
    """Check generated claims against retrieved specifications."""

    def __init__(self, embedder=None, reranker=None, model_name: str = None, *,
                 mode: str = "similarity", nli_model: str = "cross-encoder/nli-deberta-v3-xsmall",
                 pair_budget: int = 10, nli_confidence: float = 0.70):
        self.embedder = embedder
        self.reranker = reranker
        self.pair_budget = max(1, pair_budget)
        self.nli_confidence = nli_confidence
        self.nli = None
        self.nli_labels = {}
        if mode not in {"nli", "similarity"}:
            raise ValueError(f"Unknown verification mode: {mode}")
        if mode == "nli":
            try:
                from sentence_transformers import CrossEncoder

                model = CrossEncoder(nli_model, max_length=512, device="cpu")
                self.nli_labels = {
                    int(index): _NLI_LABELS[label.lower()]
                    for index, label in model.model.config.id2label.items()
                }
                self.nli = model
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
                print(f"[!] NLI unavailable; using similarity verification: {exc}")

        self.mode = "nli" if self.nli is not None else "similarity"
        print(f"[*] Verification agent ready ({self.mode})")

    def verify(self, answer: str, context_chunks: List[Dict],
               threshold: float = 0.5) -> Dict:
        """Return faithfulness and, in NLI mode, evidence for each checked claim."""
        answer = (answer or "").strip()
        if self.nli is not None:
            return self._verify_nli(answer, context_chunks, threshold)

        if any(marker in answer.lower() for marker in _REFUSAL_MARKERS):
            return self._result(1.0, threshold, answer, [], refused=True)

        claims = _split_sentences(answer)
        contexts = [chunk["text"] for chunk in context_chunks if chunk.get("text")]
        if not claims or not contexts:
            return self._result(0.0, threshold, answer, claims)

        per_claim = self._score_claims(claims, contexts)
        return self._result(float(np.mean(per_claim)), threshold, answer, claims,
                            per_claim=per_claim)

    def _verify_nli(self, answer, chunks, threshold):
        cited_claims = _cited_claims(answer)
        claims = [(text, citations) for text, citations in cited_claims
                  if not any(marker in text.lower() for marker in _REFUSAL_MARKERS)]
        if cited_claims and not claims:
            return self._result(1.0, threshold, answer, [], refused=True, details=[])
        if not claims:
            return self._result(0.0, threshold, answer, [], details=[])

        evidence = [(i, chunk) for i, chunk in enumerate(chunks, start=1) if chunk.get("text")]
        candidates = self._select_evidence(claims, evidence)
        checks = [[] for _ in claims]

        # Give each claim a first check before spending pairs on second sources.
        pairs = [(i, [options[0]]) for i, options in enumerate(candidates) if options]
        joint = []
        for i, options in enumerate(candidates):
            if len(options) == 2:
                first_hop, second_hop = (chunk.get("retrieval_hop") for _, chunk in options)
                if first_hop is not None and second_hop is not None and first_hop != second_hop:
                    joint.append((i, options))
        # Reserve room for a combined test on cross-hop claims when available.
        pairs.extend(joint)
        pairs.extend((i, [options[1]]) for i, options in enumerate(candidates) if len(options) == 2)
        pairs = pairs[:self.pair_budget]

        if pairs:
            inputs = []
            for index, sources in pairs:
                limit = 800 if len(sources) == 2 else 1600
                premise = "\n\n".join(chunk["text"][:limit] for _, chunk in sources)
                inputs.append((premise, claims[index][0]))
            predictions = self.nli.predict(inputs, batch_size=4, show_progress_bar=False,
                                           apply_softmax=True)
            for (index, sources), probabilities in zip(pairs, predictions):
                label = int(np.argmax(probabilities))
                confidence = float(probabilities[label])
                verdict = self.nli_labels[label] if confidence >= self.nli_confidence else "neutral"
                checks[index].append({
                    "status": verdict,
                    "confidence": round(confidence, 4),
                    "sources": [self._source(number, chunk) for number, chunk in sources],
                })

        details = []
        for (claim, _), claim_checks in zip(claims, checks):
            statuses = {check["status"] for check in claim_checks}
            if "contradicted" in statuses:
                status = "contradicted"
            elif "supported" in statuses:
                status = "supported"
            elif claim_checks or not evidence:
                status = "neutral"
            else:
                status = "unchecked"
            details.append({
                "claim": claim, "status": status, "checks": claim_checks,
                "conflicting_sources": {"supported", "contradicted"} <= statuses,
            })

        supported = [detail["status"] == "supported" for detail in details]
        return self._result(sum(supported) / len(claims), threshold, answer,
                            [text for text, _ in claims], per_claim=supported, details=details)

    def _select_evidence(self, claims, evidence):
        if not evidence:
            return [[] for _ in claims]
        texts = [chunk["text"] for _, chunk in evidence]
        if self.embedder is not None:
            claim_vectors = self.embedder.embed([text for text, _ in claims])
            context_vectors = self.embedder.embed(texts)
            ranks = np.argsort(-(claim_vectors @ context_vectors.T), axis=1, kind="stable")
        else:
            ranks = [range(len(evidence)) for _ in claims]

        by_number = dict(evidence)
        selections = []
        for (_, citations), ranking in zip(claims, ranks):
            order = [number for number in citations if number in by_number]
            order.extend(evidence[index][0] for index in ranking)
            selected = list(dict.fromkeys(order))[:2]
            selections.append([(number, by_number[number]) for number in selected])
        return selections

    @staticmethod
    def _source(number, chunk):
        return {
            "number": number, "chunk_id": chunk_id(chunk),
            "doc": chunk.get("doc", ""), "section_id": chunk.get("section_id", ""),
            "text": chunk["text"][:800],
        }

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
                claims: List[str], per_claim=None, refused: bool = False,
                details=None) -> Dict:
        grounded = int(np.sum(np.asarray(per_claim) >= 0.5)) if per_claim is not None else 0
        faithful = score >= threshold
        needs_retrieval = not faithful
        if details and not refused:
            faithful = faithful and all(item["status"] == "supported" for item in details)
            needs_retrieval = any(item["status"] == "neutral" for item in details)
        result = {
            "score": round(float(score), 4),
            "is_faithful": faithful,
            "needs_retrieval": needs_retrieval,
            "num_claims": len(claims),
            "grounded_claims": grounded,
            "refused": refused,
            "has_citation": bool(_CITATION.search(answer)),
            "mode": self.mode,
        }
        if details is not None:
            result["claim_details"] = details
            result["has_contradiction"] = any(item["status"] == "contradicted" for item in details)
        return result
