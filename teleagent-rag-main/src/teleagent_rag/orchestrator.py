"""TeleAgent-RAG Orchestrator — state machine with self-correction loop.

Memory layout for a 6 GB GPU (RTX 4050):
  - Generation LLM (Llama-3.2-3B-Tele-it)  -> GPU, 4-bit NF4   (~2.3 GB)
  - BGE-Large embedder                     -> CPU              (~1.3 GB
        of VRAM freed; serve-time embedding is one query + a few claims)
  - BGE-Reranker-v2-m3 (cross-encoder)      -> GPU             (shared by
        the Retrieval Agent for re-ranking AND the Verification Agent for
        claim grounding, so it is loaded only once)
"""

import time
import yaml
from typing import Dict, List
from dataclasses import dataclass, field

from .agents.query_agent import QueryAgent
from .agents.retrieval_agent import RetrievalAgent
from .agents.generation_agent import GenerationAgent
from .agents.verification_agent import VerificationAgent
from .agents.anomaly_agent import AnomalyAgent
from .ingestion.embedder import Embedder
from .ingestion.indexer import VectorStore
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
    """Multi-agent RAG orchestrator with a self-correction loop."""

    def __init__(self, config_path: str = "configs/default.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        print("[*] Initializing TeleAgent-RAG...")

        paths = self.config["paths"]
        # Serve-time embedding is a single query + a few claims, so CPU is fine
        # and frees ~1.3 GB of VRAM for the 4-bit LLM + GPU reranker.
        self.embedder = Embedder(
            model_name=self.config["models"]["embedding"]["name"],
            device=self.config["models"]["embedding"].get("device") or "cpu",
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
            reranker_device=self.config["models"]["reranker"].get("device"),
        )
        self.generation_agent = GenerationAgent(
            model_name=self.config["models"]["lightweight"]["name"],
            adapter_path=self.config["models"]["lightweight"].get("adapter_path"),
        )
        # Reuse already-loaded models for grounding — no extra model is loaded
        # for verification. The CPU embedder is the fast default; the GPU
        # cross-encoder reranker is opt-in for higher accuracy.
        verify_reranker = (self.retrieval_agent.reranker
                           if self.config["verification"].get("use_reranker")
                           else None)
        self.verification_agent = VerificationAgent(
            embedder=self.embedder,
            reranker=verify_reranker,
        )
        self.anomaly_agent = AnomalyAgent(self.embedder)

        self.max_attempts = self.config["verification"]["max_retry_attempts"]
        self.threshold = self.config["verification"]["faithfulness_threshold"]
        self.top_k = self.config["retrieval"].get("top_k_rerank", 5)
        self.relevance_gate = self.config["retrieval"].get("relevance_gate", 0.50)
        self.memory = ConversationMemory(max_turns=5)

        print("[*] TeleAgent-RAG initialized")

    def load_index(self):
        """Load the pre-built FAISS index."""
        self.vector_store.load()

    def query(self, question: str, use_memory: bool = True) -> RAGResult:
        """Run the full multi-agent pipeline with self-correction.

        Args:
            use_memory: If True, enhance the query with prior conversation
                context (multi-turn) and store this turn for future use.
        """
        t0 = time.time()
        original_question = question

        # Enhance follow-up questions with conversation context.
        if use_memory and len(self.memory) > 0:
            question = self.memory.get_enhanced_query(question)

        # Step 1: Query Agent — parse, expand, enhance.
        parsed = self.query_agent.parse(question)
        search_query = parsed.get("search_query", question)
        intent = parsed.get("intent", "general")

        # Step 2: Retrieval Agent — route + FAISS + rerank.
        chunks = self.retrieval_agent.retrieve(search_query, top_k=self.top_k)
        relevance = self.retrieval_agent.max_relevance(chunks)
        grounded = relevance >= self.relevance_gate

        # For RCA / troubleshooting queries, inject extra context chunks
        # and mark the intent so the generation agent can tailor its prompt.
        if intent == 'root_cause_analysis' and grounded:
            extra_chunks = self.retrieval_agent.retrieve(
                f"{search_query} failure cause troubleshooting", top_k=self.top_k + 2)
            seen = {id(c) for c in chunks}
            for c in extra_chunks:
                if id(c) not in seen and len(chunks) < self.top_k + 2:
                    chunks.append(c)
                    seen.add(id(c))

        answer, verification = "", {"score": 0.0, "is_faithful": False}

        # Steps 3-4: Generation + Verification with self-correction.
        for attempt in range(1, self.max_attempts + 1):
            answer = self.generation_agent.generate(
                question, chunks, intent=intent)
            verification = self.verification_agent.verify(
                answer, chunks, threshold=self.threshold
            )

            if verification["is_faithful"]:
                result = RAGResult(
                    question=original_question, answer=answer,
                    sources=self._format_sources(chunks),
                    verification=verification, attempts=attempt,
                    faithful=True, parsed_query=parsed,
                    latency=time.time() - t0,
                    relevance=relevance, grounded=grounded,
                )
                self.memory.add_turn(original_question, answer, result.sources, True)
                return result

            if attempt < self.max_attempts:
                print(f"  [!] Faithfulness {verification['score']:.2f} < "
                      f"{self.threshold} — self-correcting "
                      f"({attempt}/{self.max_attempts})")
                enhanced = (f"{question} {' '.join(parsed.get('expanded_terms', []))} "
                            f"3GPP procedure specification")
                chunks = self.retrieval_agent.retrieve(
                    enhanced, top_k=self.top_k + 2
                )

        # Max attempts reached — return best effort.
        result = RAGResult(
            question=original_question, answer=answer,
            sources=self._format_sources(chunks),
            verification=verification, attempts=self.max_attempts,
            faithful=False, parsed_query=parsed,
            latency=time.time() - t0,
            relevance=relevance, grounded=grounded,
        )
        self.memory.add_turn(original_question, answer, result.sources, False)
        return result

    def _format_sources(self, chunks: List[Dict]) -> List[Dict]:
        """Format source chunks for display."""
        out = []
        for c in chunks:
            text = c["text"]
            out.append({
                "text": (text[:200] + "...") if len(text) > 200 else text,
                "section_id": c.get("section_id", ""),
                "doc": c.get("doc", ""),
                "distance": c.get("distance", 0),
                "score": c.get("rerank_score", c.get("distance", 0)),
            })
        return out

    def detect_anomaly(self, alarm_text: str) -> RAGResult:
        """Run the anomaly detection pipeline on an alarm log or description.

        This routes the input through the Anomaly Agent (semantic alarm
        matching) + Retrieval Agent (3GPP troubleshooting context) +
        Generation Agent (structured RCA) + Verification Agent.
        """
        t0 = time.time()

        analysis = self.anomaly_agent.analyze(
            alarm_text, self.retrieval_agent, top_k=self.top_k)

        system, user = AnomalyAgent.build_rca_prompt(analysis)
        from .prompt_format import build_prompt as _bp
        prompt = _bp(system, user)

        enc = self.generation_agent.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        ).to(self.generation_agent.model.device)
        input_len = enc["input_ids"].shape[1]

        import torch as _t
        with _t.no_grad():
            outputs = self.generation_agent.model.generate(
                **enc, max_new_tokens=384, do_sample=False,
                temperature=None, top_p=None,
                pad_token_id=self.generation_agent.tokenizer.pad_token_id,
                eos_token_id=self.generation_agent._eot_ids,
            )
        answer = self.generation_agent.tokenizer.decode(
            outputs[0, input_len:], skip_special_tokens=True).strip()

        verification = self.verification_agent.verify(
            answer, analysis["chunks"], threshold=self.threshold)

        latency = time.time() - t0
        result = RAGResult(
            question=alarm_text, answer=answer,
            sources=self._format_sources(analysis["chunks"]),
            verification=verification,
            attempts=1,
            faithful=verification["is_faithful"],
            parsed_query={"mode": "anomaly_detection",
                          "matched_alarms": len(analysis["matched_alarms"])},
            latency=latency,
            relevance=self.retrieval_agent.max_relevance(analysis["chunks"]),
            grounded=analysis["has_match"],
        )
        self.memory.add_turn(alarm_text, answer, result.sources,
                             verification["is_faithful"])
        return result
