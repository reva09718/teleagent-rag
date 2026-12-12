"""Anomaly Agent — semantic alarm pattern matching + root cause correlation.

Detects RAN anomalies from alarm logs, matches them against a curated O-RAN
alarm knowledge base using BGE embeddings, and correlates with 3GPP
troubleshooting procedures to produce a structured root cause analysis.

This agent fulfills the "anomaly detection" requirement from the problem
statement (Problem 10) and the Phase 1 blueprint.
"""

import json
import os
import re
import numpy as np
from typing import Dict, List, Optional, Tuple


# Heuristic patterns that indicate input is an alarm/log rather than a question.
_ALARM_PATTERNS = re.compile(
    r"(?:alarm|alert|fault|error|fail(?:ure)?|downtime|degrad|"
    r"outage|critical|major|minor|warning|kpi|counter|"
    r"rsrp|sinr|bler|throughput|latency|drop|timeout|"
    r"handover|ho_|prach|rrc|rlc|pdcp|beam|congest)",
    re.IGNORECASE,
)


def is_alarm_input(text: str) -> bool:
    """Heuristic check: does this look like an alarm/log/anomaly input?"""
    if not text:
        return False
    hits = len(_ALARM_PATTERNS.findall(text))
    # A short alarm line with 1+ keyword, or a longer log with 2+ keywords.
    return hits >= (1 if len(text) < 200 else 2)


class AnomalyAgent:
    """Matches alarm logs against a knowledge base and correlates with 3GPP specs.

    The alarm KB is a JSON list of known RAN alarm patterns, each with probable
    causes, related 3GPP spec sections, and troubleshooting steps. The agent
    uses BGE embeddings to find the most semantically similar alarm pattern,
    then fetches the corresponding 3GPP troubleshooting context from FAISS.
    """

    def __init__(self, embedder, alarm_kb_path: str = "data/oran_alarms/alarm_kb.json",
                 match_threshold: float = 0.40):
        self.embedder = embedder
        self.match_threshold = match_threshold
        self.alarm_kb: List[Dict] = []
        self.alarm_embeddings: Optional[np.ndarray] = None
        self._load_kb(alarm_kb_path)

    def _load_kb(self, path: str):
        """Load and embed the alarm knowledge base."""
        if not os.path.exists(path):
            print(f"[!] Alarm KB not found at {path}")
            return
        with open(path, "r", encoding="utf-8") as f:
            self.alarm_kb = json.load(f)
        if not self.alarm_kb:
            print("[!] Alarm KB is empty")
            return
        # Build a search string for each alarm: type + symptoms + causes.
        search_texts = [self._alarm_search_text(a) for a in self.alarm_kb]
        self.alarm_embeddings = self.embedder.embed(search_texts)
        print(f"[*] Alarm KB loaded: {len(self.alarm_kb)} patterns, "
              f"{self.alarm_embeddings.shape[1]}-dim embeddings")

    @staticmethod
    def _alarm_search_text(alarm: Dict) -> str:
        """Concatenate the searchable fields of an alarm entry."""
        parts = [alarm.get("alarm_type", ""),
                 alarm.get("symptoms", ""),
                 " ".join(alarm.get("probable_causes", []))]
        return " ".join(p for p in parts if p)

    def detect(self, text: str) -> bool:
        """Return True if the input looks like an alarm/anomaly log."""
        return is_alarm_input(text)

    def match(self, alarm_text: str, top_n: int = 3) -> List[Tuple[Dict, float]]:
        """Find the top-N most similar alarm patterns in the KB.

        Returns a list of (alarm_entry, cosine_similarity) tuples.
        """
        if self.alarm_embeddings is None or not self.alarm_kb:
            return []
        query_emb = self.embedder.embed_query(alarm_text)
        # BGE embeddings are normalized, so dot product = cosine similarity.
        sims = (self.alarm_embeddings @ query_emb).flatten()
        ranked = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in ranked[:top_n]:
            if score >= self.match_threshold:
                results.append((self.alarm_kb[idx], float(score)))
        return results

    def analyze(self, alarm_text: str, retrieval_agent, top_k: int = 5
                ) -> Dict:
        """Full anomaly detection pipeline: match alarm + retrieve 3GPP context.

        Args:
            alarm_text: Raw alarm log or anomaly description.
            retrieval_agent: RetrievalAgent for fetching 3GPP troubleshooting context.
            top_k: Number of 3GPP chunks to retrieve.

        Returns:
            Dict with matched alarms, 3GPP context chunks, and structured
            RCA prompt for the generation agent.
        """
        matches = self.match(alarm_text, top_n=3)

        if not matches:
            print("[Anomaly] No matching alarm patterns found above threshold")
            # Still try to retrieve 3GPP context for troubleshooting.
            chunks = retrieval_agent.retrieve(
                f"{alarm_text} failure cause troubleshooting 3GPP",
                top_k=top_k, keyword_query=alarm_text)
            return {
                "matched_alarms": [],
                "chunks": chunks,
                "alarm_text": alarm_text,
                "has_match": False,
            }

        # Build a search query from the top match to retrieve relevant 3GPP
        # troubleshooting procedures.
        top_alarm = matches[0][0]
        search_query = (f"{top_alarm['alarm_type']} {top_alarm.get('related_spec', '')} "
                        f"troubleshooting procedure")
        print(f"[Anomaly] Top match: {top_alarm['alarm_id']} "
              f"({top_alarm['alarm_type']}, score={matches[0][1]:.2f})")

        chunks = retrieval_agent.retrieve(search_query, top_k=top_k, keyword_query=alarm_text)

        return {
            "matched_alarms": [
                {"alarm": a, "score": s} for a, s in matches
            ],
            "chunks": chunks,
            "alarm_text": alarm_text,
            "has_match": True,
        }

    @staticmethod
    def build_rca_prompt(analysis: Dict) -> Tuple[str, str]:
        """Build the system + user prompt for structured RCA generation.

        Returns (system_prompt, user_prompt) to pass to the generation agent.
        """
        system = (
            "You are a telecom RAN anomaly detection and root cause analysis expert. "
            "Analyze the alarm input and matched patterns to produce a structured "
            "root cause analysis. Structure your answer as:\n"
            "1. **Detected Anomaly**: What alarm pattern was matched\n"
            "2. **Probable Root Causes**: Ranked list of likely causes\n"
            "3. **3GPP Reference**: Relevant specification sections\n"
            "4. **Recommended Actions**: Step-by-step troubleshooting\n"
            "5. **Affected KPIs**: Which performance metrics are impacted\n"
            "Cite 3GPP sources as [Source N]. Be specific and actionable."
        )

        user_parts = []
        user_parts.append(f"Alarm Input:\n{analysis['alarm_text']}")

        if analysis["matched_alarms"]:
            user_parts.append("\nMatched Alarm Patterns:")
            for i, m in enumerate(analysis["matched_alarms"], 1):
                alarm = m["alarm"]
                user_parts.append(
                    f"\n[Match {i}] {alarm['alarm_id']} — {alarm['alarm_type']} "
                    f"(similarity: {m['score']:.1%})")
                user_parts.append(f"  Severity: {alarm.get('severity', 'unknown')}")
                user_parts.append(f"  Symptoms: {alarm.get('symptoms', 'N/A')}")
                user_parts.append(f"  Probable Causes: {'; '.join(alarm.get('probable_causes', []))}")
                user_parts.append(f"  Related Spec: {alarm.get('related_spec', 'N/A')}")
                user_parts.append(f"  Troubleshooting: {alarm.get('troubleshooting', 'N/A')}")
                user_parts.append(f"  KPIs: {', '.join(alarm.get('kpis', []))}")

        if analysis["chunks"]:
            user_parts.append("\n3GPP Context:")
            for i, chunk in enumerate(analysis["chunks"][:4], 1):
                tag = f"{chunk.get('doc', '')} {chunk.get('section_id', '')}".strip()
                user_parts.append(f"\n[Source {i}] ({tag})\n{chunk['text'][:500]}")

        return system, "\n".join(user_parts)
