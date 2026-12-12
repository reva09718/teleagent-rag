"""LangGraph orchestration for local TeleAgent-RAG."""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, TypedDict

import yaml
from langgraph.graph import END, START, StateGraph

from .agents.anomaly_agent import AnomalyAgent
from .agents.generation_agent import GenerationAgent
from .agents.query_agent import QueryAgent
from .agents.retrieval_agent import RetrievalAgent
from .agents.verification_agent import VerificationAgent
from .ingestion.embedder import Embedder
from .ingestion.indexer import VectorStore
from .ingestion.keyword_index import chunk_id, tokenize
from .memory.conversation import ConversationMemory


@dataclass
class RAGResult:
    """Result from the RAG pipeline."""
    question: str
    answer: str
    sources: List[Dict]
    verification: Dict
    attempts: int
    faithful: bool
    parsed_query: Dict = field(default_factory=dict)
    latency: float = 0.0
    relevance: float = 0.0
    grounded: bool = True


class RAGState(TypedDict, total=False):
    question: str
    conversation_context: str
    use_memory: bool
    parsed_query: Dict
    search_query: str
    intent: str
    chunks: List[Dict]
    abbreviation: Optional[tuple]
    definition_found: bool
    relevance: Optional[float]
    extra_searches: int
    follow_up_query: str
    draft: str
    verification: Dict
    attempts: int
    diagnostic: bool
    anomaly: Dict


def run_query(question: str, config_path: str = "configs/default.yaml") -> str:
    """CLI entry point for a single query."""
    rag = TeleAgentRAG(config_path)
    rag.load_index()
    result = rag.query(question)

    out = f"\n{'='*64}\nQ: {result.question}\n{'='*64}\n"
    out += f"A: {result.answer}\n\n"
    out += (f"Verification: score={result.verification.get('score', 0):.2f} | "
            f"faithful={result.faithful} | attempts={result.attempts} | "
            f"latency={result.latency:.1f}s\n")
    out += f"\nSources ({len(result.sources)}):\n"
    for src in result.sources:
        out += (f"  [{src.get('doc','')} {src.get('section_id','')}] "
                f"(score: {src.get('score', src.get('distance', 0)):.3f}) "
                f"{src['text']}\n")
    out += f"{'='*64}\n"
    return out


class TeleAgentRAG:
    """Coordinate the existing agents in a single compiled graph."""

    def __init__(self, config_path: str = "configs/default.yaml"):
        with open(config_path, encoding="utf-8") as config_file:
            self.config = yaml.safe_load(config_file)

        print("[*] Initializing TeleAgent-RAG...")
        paths = self.config["paths"]
        retrieval = self.config["retrieval"]
        verification = self.config["verification"]
        models = self.config["models"]
        self.embedder = Embedder(
            model_name=models["embedding"]["name"],
            device=models["embedding"].get("device") or "cpu",
        )
        self.vector_store = VectorStore(
            index_path=f"{paths['index_dir']}/main.index",
            metadata_path=f"{paths['index_dir']}/main_meta.json",
        )
        self.query_agent = QueryAgent()
        self.retrieval_agent = RetrievalAgent(
            self.embedder, self.vector_store,
            router_path=f"{paths['models_cache']}/nn_router.pt",
            categories=self.config["router"]["categories"],
            use_reranker=True,
            reranker_device=models["reranker"].get("device"),
            candidate_k=retrieval.get("top_k_retrieve", 20),
        )
        self.generation_agent = GenerationAgent(
            model_name=models["lightweight"]["name"],
            adapter_path=models["lightweight"].get("adapter_path"),
        )
        self.verification_agent = VerificationAgent(
            embedder=self.embedder,
            reranker=self.retrieval_agent.reranker if verification.get("use_reranker") else None,
            mode=verification.get("mode", "similarity"),
            nli_model=verification.get("nli_model", "cross-encoder/nli-deberta-v3-xsmall"),
            pair_budget=verification.get("nli_pair_budget", 10),
            nli_confidence=verification.get("nli_confidence", 0.70),
        )
        self.anomaly_agent = AnomalyAgent(self.embedder)

        self.max_attempts = max(1, verification.get("max_retry_attempts", 3))
        self.threshold = verification["faithfulness_threshold"]
        self.top_k = retrieval.get("top_k_rerank", 5)
        self.relevance_gate = retrieval.get("relevance_gate", 0.50)
        self.follow_up_enabled = retrieval.get("follow_up_enabled", True)
        self.memory = ConversationMemory(max_turns=5)
        self.graph = self._build_graph()
        print("[*] TeleAgent-RAG initialized")

    def _build_graph(self):
        graph = StateGraph(RAGState)
        graph.add_node("query", self._parse_query)
        graph.add_node("retrieval", self._retrieve)
        graph.add_node("plan_follow_up", self._plan_follow_up)
        graph.add_node("anomaly", self._analyze_anomaly)
        graph.add_node("generation", self._generate)
        graph.add_node("verification", self._verify)

        graph.add_conditional_edges(START, lambda state: "anomaly" if state["diagnostic"] else "query",
                                    ["anomaly", "query"])
        graph.add_edge("query", "retrieval")
        graph.add_conditional_edges("retrieval", self._after_retrieval,
                                    ["retrieval", "plan_follow_up", "generation", END])
        graph.add_conditional_edges(
            "plan_follow_up",
            lambda state: "retrieval" if state["follow_up_query"] else "generation",
            ["retrieval", "generation"],
        )
        graph.add_edge("anomaly", "generation")
        graph.add_edge("generation", "verification")
        graph.add_conditional_edges("verification", self._after_verification,
                                    ["generation", "retrieval", END])
        return graph.compile()

    def load_index(self):
        """Load the prebuilt FAISS index and prepare BM25 from its metadata."""
        self.vector_store.load()

    def _parse_query(self, state: RAGState) -> RAGState:
        parsed = self.query_agent.parse(state["question"])
        search_query = parsed.get("search_query", state["question"])
        use_memory = state["use_memory"]
        if use_memory:
            search_query = self.memory.get_enhanced_query(search_query)
        return {
            "parsed_query": parsed,
            "abbreviation": self.query_agent.abbreviation_lookup(state["question"]),
            "conversation_context": self.memory.get_context() if use_memory else "",
            "search_query": search_query,
            "intent": parsed.get("intent", "general"),
        }

    def _retrieve(self, state: RAGState) -> RAGState:
        search_query = state["search_query"]
        keyword_query = state["question"]
        extra_searches = state["extra_searches"]
        follow_up = state.get("follow_up_query")
        previous = state.get("chunks", [])
        attempts = state["attempts"]

        if not attempts and not extra_searches and "chunks" not in state and state.get("abbreviation"):
            abbreviation, expansion = state["abbreviation"]
            evidence = self.retrieval_agent.find_abbreviation(abbreviation, expansion)
            if evidence is not None:
                return {
                    "definition_found": True,
                    "chunks": [evidence],
                    "relevance": 1.0,
                    "draft": f"{evidence['abbreviation']} stands for {expansion}. [Source 1]",
                    "verification": {
                        "score": 1.0, "is_faithful": True, "needs_retrieval": False,
                        "num_claims": 1, "grounded_claims": 1, "refused": False,
                        "has_citation": True, "mode": "exact_definition",
                    },
                }

        if attempts:
            # This is a verification retry, not another pre-answer search.
            gap = next(
                (detail["claim"] for detail in state["verification"].get("claim_details", [])
                 if detail["status"] == "neutral"),
                "",
            )
            terms = " ".join(state["parsed_query"].get("expanded_terms", []))
            search_query = f"{search_query} {terms} {gap} 3GPP procedure specification"
            keyword_query = gap or keyword_query
        elif follow_up:
            search_query = keyword_query = follow_up

        broaden = "chunks" in state and not attempts and not follow_up
        chunks = self.retrieval_agent.retrieve(
            search_query, top_k=self.top_k, keyword_query=keyword_query, broaden=broaden
        )

        hop = attempts + 1 if attempts else int("chunks" in state)
        chunks = [dict(chunk, retrieval_hop=hop) for chunk in chunks]
        if attempts or follow_up:
            chunks = self._merge_evidence(previous, chunks)
        elif broaden and not chunks:
            chunks = previous

        return {
            "chunks": chunks,
            "relevance": self.retrieval_agent.max_relevance(chunks, default=None),
            "extra_searches": extra_searches + int("chunks" in state and not attempts),
        }

    def _merge_evidence(self, previous: List[Dict], extra: List[Dict]) -> List[Dict]:
        """Give both searches a chance to contribute to the existing prompt budget."""
        seen = {chunk_id(chunk) for chunk in previous}
        novel = []
        for chunk in extra:
            identity = chunk_id(chunk)
            if identity not in seen:
                seen.add(identity)
                novel.append(chunk)
        if not novel:
            return previous[:self.top_k]

        # The follow-up looks for one fact. Make room for its best new passage
        # while retaining as much of the first search as the prompt allows.
        keep = max(0, min(self.top_k, GenerationAgent.PROMPT_CHUNKS) - 1)
        return (previous[:keep] + novel[:1] + previous[keep:] + novel[1:])[:self.top_k]

    def _after_retrieval(self, state: RAGState) -> str:
        if state.get("definition_found"):
            return END
        if state["attempts"] or state["extra_searches"]:
            return "generation"
        relevance = state["relevance"]
        if relevance is not None and relevance < self.relevance_gate:
            return "retrieval"
        if (self.follow_up_enabled and state["chunks"]
                and self._likely_multi_part(state["question"], state["intent"])):
            return "plan_follow_up"
        return "generation"

    @staticmethod
    def _likely_multi_part(question: str, intent: str) -> bool:
        question = question.lower().strip()
        multipart = question.count("?") > 1 or bool(re.search(
            r"\b(?:and|then)\s+(?:(?:how|why|when|what|which|where|who)\b|"
            r"(?:explain|describe|compare|identify|list|diagnose|troubleshoot)\b)", question
        ))
        definition = bool(re.match(r"^(?:what (?:is|are)|define)\b", question))
        return multipart or intent == "comparison" or (intent == "root_cause_analysis" and not definition)

    def _plan_follow_up(self, state: RAGState) -> RAGState:
        raw = self.generation_agent.plan_follow_up(state["question"], state["chunks"])
        try:
            follow_up = json.loads(raw)
        except (ValueError, TypeError):
            follow_up = None

        if not isinstance(follow_up, str):
            return {"follow_up_query": ""}
        query = follow_up.strip()
        tokens = tokenize(query)
        first_queries = (state["search_query"], state["parsed_query"].get("search_query", ""),
                         state["question"])
        if (not tokens or query.casefold() in {"null", "none"} or len(query) > 160
                or len(query.splitlines()) != 1 or query.endswith(".")
                or any(tokens == tokenize(first) for first in first_queries)):
            return {"follow_up_query": ""}
        return {"follow_up_query": query}

    def _analyze_anomaly(self, state: RAGState) -> RAGState:
        analysis = self.anomaly_agent.analyze(
            state["question"], self.retrieval_agent, top_k=self.top_k
        )
        chunks = analysis["chunks"]
        return {
            "anomaly": analysis,
            "chunks": chunks,
            "parsed_query": {"mode": "anomaly_detection",
                             "matched_alarms": len(analysis["matched_alarms"])},
            "relevance": self.retrieval_agent.max_relevance(chunks, default=None),
        }

    def _generate(self, state: RAGState) -> RAGState:
        if state["diagnostic"]:
            system, user = self.anomaly_agent.build_rca_prompt(state["anomaly"])
            draft = self.generation_agent.complete(system, user, max_new_tokens=384)
        else:
            feedback = self._verification_feedback(state.get("verification", {}))
            draft = self.generation_agent.generate(
                state["question"], state["chunks"], intent=state["intent"],
                conversation_context=state["conversation_context"], verification_feedback=feedback,
            )
        return {"draft": draft, "attempts": state["attempts"] + 1}

    @staticmethod
    def _verification_feedback(verification: Dict) -> str:
        details = verification.get("claim_details", [])
        if not details:
            return ""
        lines = []
        for detail in details:
            if detail["status"] != "contradicted":
                continue
            lines.append(f"Revise the contradicted claim: {detail['claim']}")
            if detail["conflicting_sources"]:
                lines.append("Flag the disagreement between applicable sources.")
            for check in detail["checks"]:
                if check["status"] not in {"supported", "contradicted"}:
                    continue
                for source in check["sources"]:
                    lines.append(f"{check['status'].capitalize()} by [Source {source['number']}] "
                                 f"{source['doc']} {source['section_id']}: {source['text'][:400]}")
        lines.append("Use only supported facts. Omit or qualify facts you cannot establish.")
        return "\n".join(lines[:8])

    def _verify(self, state: RAGState) -> RAGState:
        return {"verification": self.verification_agent.verify(
            state["draft"], state["chunks"], threshold=self.threshold
        )}

    def _after_verification(self, state: RAGState) -> str:
        verification = state["verification"]
        if state["diagnostic"] or verification["is_faithful"] or state["attempts"] >= self.max_attempts:
            return END
        if verification.get("has_contradiction"):
            return "generation"
        return "retrieval" if verification["needs_retrieval"] else "generation"

    @staticmethod
    def _partial_answer(verification: Dict) -> str:
        supported, unresolved = [], []
        for detail in verification.get("claim_details", []):
            status = detail["status"]
            claim = detail["claim"]
            conflict = detail.get("conflicting_sources", False)
            applicable = {"supported", "contradicted"} if conflict else {status}
            sources = sorted({
                source["number"] for check in detail["checks"] if check["status"] in applicable
                for source in check["sources"]
            })
            citations = " ".join(f"[Source {number}]" for number in sources)
            if status == "supported":
                supported.append(f"- {claim} {citations}".rstrip())
            elif status == "contradicted":
                label = "Applicable sources disagree" if conflict else "Contradicted"
                unresolved.append(f"- {label} ({citations}). {claim}")
            else:
                label = "Unchecked" if status == "unchecked" else "Insufficient evidence"
                unresolved.append(f"- {label}. {claim}")

        answer = "Supported findings\n" + "\n".join(supported) if supported else (
            "I could not verify an answer from the retrieved specifications."
        )
        if unresolved:
            answer += "\n\nCould not verify\n" + "\n".join(unresolved)
        return answer

    def query(self, question: str, use_memory: bool = True) -> RAGResult:
        """Answer a normal question, optionally using the recent conversation."""
        return self._run(question, diagnostic=False, use_memory=use_memory)

    def detect_anomaly(self, alarm_text: str) -> RAGResult:
        """Diagnose an explicit alarm or KPI input and verify the draft once."""
        return self._run(alarm_text, diagnostic=True, use_memory=False)

    def _run(self, question: str, *, diagnostic: bool, use_memory: bool) -> RAGResult:
        started = time.perf_counter()
        state = self.graph.invoke({
            "question": question,
            "use_memory": use_memory,
            "diagnostic": diagnostic,
            "extra_searches": 0,
            "attempts": 0,
        }, config={"recursion_limit": max(25, self.max_attempts * 3 + 7)})
        verification = state["verification"]
        faithful = verification["is_faithful"]
        answer = state["draft"]
        if not diagnostic and not faithful and verification.get("mode") == "nli":
            answer = self._partial_answer(verification)

        relevance = state["relevance"]
        grounded = relevance is not None and relevance >= self.relevance_gate
        result = RAGResult(
            question=question, answer=answer, sources=self._format_sources(state["chunks"]),
            verification=verification, attempts=state["attempts"], faithful=faithful,
            parsed_query=state["parsed_query"], latency=time.perf_counter() - started,
            relevance=relevance or 0.0,
            grounded=state["anomaly"]["has_match"] if diagnostic else grounded,
        )
        self.memory.add_turn(question, answer, result.sources, faithful)
        return result

    def _format_sources(self, chunks: List[Dict]) -> List[Dict]:
        """Keep citation positions aligned with the public source list."""
        out = []
        for chunk in chunks:
            text = chunk["text"]
            out.append({
                "text": (text[:200] + "...") if len(text) > 200 else text,
                "section_id": chunk.get("section_id", ""),
                "doc": chunk.get("doc", ""),
                "distance": chunk.get("distance", 0),
                "score": chunk.get("rerank_score", chunk.get("distance", 0)),
            })
        return out
