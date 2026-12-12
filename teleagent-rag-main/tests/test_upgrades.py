"""Regression checks for TeleAgent-RAG without downloading models."""

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from teleagent_rag.agents.anomaly_agent import AnomalyAgent
from teleagent_rag.agents.query_agent import QueryAgent
from teleagent_rag.agents.retrieval_agent import RetrievalAgent
from teleagent_rag.agents.verification_agent import VerificationAgent
from teleagent_rag.ingestion.indexer import VectorStore
from teleagent_rag.ingestion.keyword_index import tokenize
from teleagent_rag.memory.conversation import ConversationMemory
from teleagent_rag.orchestrator import RAGResult, TeleAgentRAG


def passage(name, doc="other", relevance=None, hop=None):
    chunk = {"chunk_id": name, "doc": doc, "section_id": "5.1", "text": name}
    if relevance is not None:
        chunk["relevance"] = relevance
    if hop is not None:
        chunk["retrieval_hop"] = hop
    return chunk


def test_bm25_and_faiss_share_ids_after_reloading(tmp_path):
    assert tokenize("T304 RRCReconfiguration F1-C 38.331") == [
        "t304", "rrcreconfiguration", "f1-c", "38.331"
    ]
    store = VectorStore(str(tmp_path / "main.index"), str(tmp_path / "meta.json"))
    chunks = [
        {"text": "UE releases a reserved preamble.", "doc": "ts_138331v170100p",
         "title": "T304 expiry", "section_id": "5.3.5.8.3"},
        {"text": "Transport connects the network units.", "doc": "ts_138401_rel17",
         "title": "F1-C", "section_id": "6.1.2"},
    ]
    store.build(np.eye(2, dtype=np.float32), chunks)
    store.load()
    dense = store.search(np.array([1, 0], dtype=np.float32), k=1)
    keyword = store.search_keywords("T304 38.331", k=1)
    assert keyword[0]["section_id"] == "5.3.5.8.3"
    assert dense[0]["chunk_id"] == keyword[0]["chunk_id"]
    assert len(RetrievalAgent._fuse(dense, keyword)) == 1
    assert store.search_keywords("missing-identifier", k=1) == []


@pytest.mark.parametrize("confidence,routing,broaden", [
    (0.95, "shortlist", False), (0.70, "shortlist", False),
    (0.95, "off", False), (0.95, "shortlist", True),
    (0.95, "shortlist-missing", False), (0.95, "shortlist-unmapped", False),
])
def test_reranker_shortlist(confidence, routing, broaden):
    rows = [passage(f"chunk-{i}", "ts_138331" if i in {27, 29} else "other")
            for i in range(35)]
    # Overlap once, and include a duplicate late in the keyword rank list.
    store = SimpleNamespace(
        search=lambda query, k: rows[:19],
        search_keywords=lambda query, k: [rows[0], *rows[19:30], rows[29]],
    )
    agent = RetrievalAgent(SimpleNamespace(embed_query=lambda query: np.ones(2)), store)
    router_calls = []
    def predict(vector):
        router_calls.append(vector)
        return [confidence, 1 - confidence, 0, 0]
    router = SimpleNamespace(predict_proba=predict)
    agent.router = None if routing == "shortlist-missing" else router
    if routing == "shortlist-unmapped":
        agent.categories[0] = "unmapped"
    candidate_lists = []
    agent.reranker = SimpleNamespace(predict=lambda pairs: candidate_lists.append(pairs) or [2] * len(pairs))
    policy = "off" if routing == "off" else "shortlist"
    result = agent.retrieve("expanded", keyword_query="F1-C", top_k=3, routing=policy,
                            broaden=broaden)
    ranking = agent._fuse(rows[:19], [rows[0], *rows[19:30], rows[29]])
    sent = [text for _, text in candidate_lists[0]]
    assert len(sent) == len(set(sent)) == 20
    assert sent[:15] == [chunk["text"] for chunk in ranking[:15]]
    if confidence > 0.70 and routing == "shortlist" and not broaden:
        preferred = ["chunk-27", "chunk-29"]
        remaining = [chunk["text"] for chunk in ranking[15:] if chunk["text"] not in preferred]
        assert sent[15:] == preferred + remaining[:3]
    else:
        assert sent == [chunk["text"] for chunk in ranking[:20]]
    assert len(router_calls) == int(not broaden and routing not in {"off", "shortlist-missing"})
    assert len(result) == 3


def test_retrieval_modes_and_dense_fallback():
    calls = []
    def dense(vector, k):
        calls.append(("dense", k))
        return [passage("semantic")]
    def keyword(query, k):
        calls.append((query, k))
        return []
    agent = RetrievalAgent(SimpleNamespace(embed_query=lambda query: np.ones(2)),
                           SimpleNamespace(search=dense, search_keywords=keyword))
    assert [chunk["text"] for chunk in agent.retrieve("expanded", keyword_query="identifier",
                                                       broaden=True)] == ["semantic"]
    assert calls == [("dense", 40), ("identifier", 40)]
    calls.clear()
    assert agent.retrieve("expanded", keyword_query="identifier", mode="keyword") == []
    assert calls == [("identifier", 20)]
    calls.clear()
    assert agent.retrieve("expanded", mode="dense")[0]["text"] == "semantic"
    assert calls == [("dense", 20)]


def test_raw_reranker_logit_is_normalized_once():
    store = SimpleNamespace(search=lambda vector, k: [passage("weak")])
    agent = RetrievalAgent(SimpleNamespace(embed_query=lambda query: np.ones(2)), store)
    agent.reranker = SimpleNamespace(predict=lambda pairs: [-2.0])
    result = agent.retrieve("expanded", mode="dense")
    assert agent.max_relevance(result) == pytest.approx(0.1192, abs=.0001)


def pipeline(searches, verifications=(), plan="null"):
    rag = TeleAgentRAG.__new__(TeleAgentRAG)
    rag.query_agent = QueryAgent()
    rag.max_attempts = 3
    rag.top_k = 5
    rag.threshold = 0.55
    rag.relevance_gate = 0.50
    rag.follow_up_enabled = True
    rag.memory = ConversationMemory()
    history = []
    searches, verifications = deque(searches), deque(verifications)

    def retrieve(query, **kwargs):
        history.append(("retrieval", query, kwargs))
        return searches.popleft()

    def generate(question, chunks, **kwargs):
        history.append(("generation", question, chunks, kwargs))
        return "Draft answer"

    def follow_up(question, chunks):
        history.append(("planner", question))
        return plan

    def verify(*args, **kwargs):
        history.append(("verification",))
        if verifications:
            return verifications.popleft()
        return {"is_faithful": True, "needs_retrieval": False, "score": 1.0}

    rag.retrieval_agent = RetrievalAgent(None, None)
    rag.retrieval_agent.retrieve = retrieve
    rag.generation_agent = SimpleNamespace(
        generate=generate, plan_follow_up=follow_up,
        complete=lambda system, user, **kwargs: history.append(("diagnostic", user)) or "RCA",
    )
    rag.verification_agent = SimpleNamespace(verify=verify)
    rag.anomaly_agent = AnomalyAgent.__new__(AnomalyAgent)
    rag.anomaly_agent.match = lambda *args, **kwargs: []
    rag.graph = rag._build_graph()
    return rag, history


def test_acronym_answer_uses_exact_source_without_generation(tmp_path):
    rag, history = pipeline([])
    store = VectorStore(str(tmp_path / "main.index"), str(tmp_path / "meta.json"))
    store.build(np.eye(2, dtype=np.float32), [
        dict(passage("RRC messages can be segmented"), title="Segmentation"),
        dict(passage("RRC \nRadio Resource Control \n", doc="spec"), title="Abbreviations"),
    ])
    rag.retrieval_agent.vector_store = store
    result = rag.query("What is RRC?")
    assert result.answer == "RRC stands for Radio Resource Control. [Source 1]"
    assert result.sources[0]["text"] == "RRC Radio Resource Control"
    assert result.faithful and result.grounded
    assert result.verification["mode"] == "exact_definition"
    assert result.attempts == 0 and not history


def test_expanded_search_uses_full_term_and_definition_shortcut_is_narrow():
    agent = QueryAgent()
    assert agent.parse("How does RRC reconfiguration work?")["search_query"].endswith(
        "Radio Resource Control"
    )
    assert agent.abbreviation_lookup("What is RRC reconfiguration?") is None
    assert agent.abbreviation_lookup("What does RRC stand for?") == (
        "rrc", "Radio Resource Control"
    )
    assert not agent.parse("What is causal reasoning?")["expanded_terms"]


def test_acronym_without_exact_evidence_uses_normal_pipeline(tmp_path):
    rag, history = pipeline([[passage("RRC message segmentation", relevance=.8)]])
    store = VectorStore(str(tmp_path / "main.index"), str(tmp_path / "meta.json"))
    store.build(np.eye(1, dtype=np.float32), [passage("RRC messages can be segmented")])
    rag.retrieval_agent.vector_store = store
    result = rag.query("What is RRC?")
    assert result.answer == "Draft answer"
    assert [step[0] for step in history] == ["retrieval", "generation", "verification"]


@pytest.mark.parametrize("relevance", [0.50, 0.8, None])
def test_simple_question_skips_planning_and_missing_scores_skip_broadening(relevance):
    rag, history = pipeline([[passage("first", relevance=relevance)]])
    result = rag.query("What is T304?")
    assert [step[0] for step in history] == ["retrieval", "generation", "verification"]
    assert result.grounded == (relevance is not None)
    assert result.attempts == len(rag.memory) == 1


def test_weak_retrieval_broadens_once_and_shares_planner_budget():
    first = [passage("first", relevance=.1)]
    wider = [passage("second", relevance=.3)]
    rag, history = pipeline([first, wider], plan='"targeted query"')
    result = rag.query("Why did handover fail and how does T304 apply?")
    assert [step[0] for step in history] == ["retrieval", "retrieval", "generation", "verification"]
    assert history[1][2]["broaden"]
    assert not result.grounded and result.relevance == .3


@pytest.mark.parametrize("plan", [
    "null", '"null"', "", "{", '"   "', '"Why did T304 expire?"',
    '{"query": "another search"}', '"This is a statement from a passage."',
])
def test_no_follow_up_on_null_malformed_empty_or_repeated_output(plan):
    rag, history = pipeline([[passage("first", relevance=.7)]], plan=plan)
    rag.query("Why did T304 expire?")
    assert [step[0] for step in history] == ["retrieval", "planner", "generation", "verification"]


def test_follow_up_merges_distinct_passages_and_preserves_the_original_question():
    first = [passage("same", relevance=.8)]
    rag, history = pipeline([first, [*first, passage("missing clause", relevance=.7)]],
                            plan='"T304 expiry action"')
    question = "Why did T304 expire?"
    result = rag.query(question)
    assert [step[0] for step in history] == [
        "retrieval", "planner", "retrieval", "generation", "verification"
    ]
    assert history[2][1] == history[2][2]["keyword_query"] == "T304 expiry action"
    assert history[3][1] == question
    assert [source["text"] for source in result.sources] == ["same", "missing clause"]
    assert [chunk["retrieval_hop"] for chunk in history[3][2]] == [0, 1]


def test_evidence_merge_keeps_three_original_passages_and_one_new_prompt_source():
    rag, _ = pipeline([])
    original = [passage(f"first-{i}") for i in range(5)]
    extra = [original[1], passage("missing"), passage("missing"), passage("secondary")]
    assert [chunk["text"] for chunk in rag._merge_evidence(original, extra)] == [
        "first-0", "first-1", "first-2", "missing", "first-3"
    ]


def test_verification_revision_and_retrieval_share_attempt_limit():
    source = {"number": 1, "doc": "spec", "section_id": "5", "text": "Correct procedure"}
    contradiction = {"has_contradiction": True, "needs_retrieval": False, "is_faithful": False,
                     "mode": "nli", "claim_details": [{"status": "contradicted", "claim": "Reversed",
                         "conflicting_sources": False, "checks": [{"status": "contradicted",
                                                                  "sources": [source]}]}]}
    missing = {"has_contradiction": False, "needs_retrieval": True, "is_faithful": False,
               "mode": "nli", "claim_details": [{"status": "neutral", "claim": "Unknown", "checks": []}]}
    rag, history = pipeline(
        [[passage("first", relevance=.2)], [passage("wider", relevance=.3)], [passage("revision")]],
        [contradiction, missing, missing],
    )
    result = rag.query("Why did handover fail?")
    assert [step[0] for step in history] == [
        "retrieval", "retrieval", "generation", "verification", "generation",
        "verification", "retrieval", "generation", "verification",
    ]
    assert "Correct procedure" in history[4][3]["verification_feedback"]
    assert sum(step[2]["broaden"] for step in history if step[0] == "retrieval") == 1
    assert result.attempts == 3 and not result.faithful
    assert "Could not verify" in result.answer


def test_explicit_alarm_uses_shared_generation_and_one_verification():
    failed = {"needs_retrieval": True, "is_faithful": False, "score": 0.0}
    rag, history = pipeline([[passage("alarm clause", relevance=.7)]], [failed])
    result = rag.detect_anomaly("KPI alarm: high BLER")
    assert isinstance(result, RAGResult)
    assert result.parsed_query["mode"] == "anomaly_detection"
    assert result.attempts == 1 and len(rag.memory) == 1
    assert [step[0] for step in history] == ["retrieval", "diagnostic", "verification"]


def test_nli_passage_order_joint_support_conflict_and_budget():
    verifier = VerificationAgent(pair_budget=3)
    verifier.mode = "nli"
    verifier.nli_labels = {0: "supported", 1: "neutral", 2: "contradicted"}
    seen = []
    def predict(pairs, **kwargs):
        seen.extend(pairs)
        if len(pairs) == 1:
            return [[0, 1, 0]]
        return [[0, 1, 0], [1, 0, 0], [0, 1, 0]]
    verifier.nli = SimpleNamespace(predict=predict)
    first = passage("Premise from hop one.", hop=0)
    second = passage("Premise from hop two.", hop=1)
    result = verifier.verify("The two facts are combined. [Source 2]", [first, second])
    assert seen[0] == (second["text"], "The two facts are combined.")
    assert seen[1][0] == f"{second['text']}\n\n{first['text']}"
    assert result["is_faithful"] and result["claim_details"][0]["status"] == "supported"

    verifier.nli.predict = lambda pairs, **kwargs: [[1, 0, 0], [0, 0, 1]]
    verifier.pair_budget = 2
    result = verifier.verify("The source claims this.", [first, dict(second, retrieval_hop=0)])
    assert not result["is_faithful"] and result["has_contradiction"]
    assert result["claim_details"][0]["conflicting_sources"]

    verifier.nli.predict = predict
    verifier.pair_budget = 1
    result = verifier.verify("The first claim. A second claim.", [first])
    assert [detail["status"] for detail in result["claim_details"]] == ["neutral", "unchecked"]


def test_query_uses_filtered_memory_for_dense_search():
    rag, history = pipeline([[passage("first", relevance=.7)]])
    rag.memory.add_turn("Good earlier question", "verified answer", [], True)
    rag.memory.add_turn("Bad earlier question", "unverified answer", [], False)
    rag.query("Which one?")
    dense_query = history[0][1]
    assert "Good earlier question" in dense_query
    assert "Bad earlier question" in dense_query
    assert "verified answer" in dense_query and "unverified answer" not in dense_query
    assert history[0][2]["keyword_query"] == "Which one?"
    assert history[1][1] == "Which one?"


def test_memory_filters_answers_at_read_time():
    memory = ConversationMemory()
    for i in range(4):
        memory.add_turn(f"old question {i}", "old answer", [], True)
    memory.add_turn("Good question", "verified " + "x" * 250, [], True)
    memory.add_turn("Bad question", "ungrounded answer", [], False)
    context = memory.get_enhanced_query("Follow-up")
    assert "Good question" in context and "Bad question" in context
    assert "verified " + "x" * 191 in context
    assert "verified " + "x" * 192 not in context
    assert "ungrounded answer" not in context and "old question 2" not in context
    assert len(memory) == 5 and memory.turns[-1].answer == "ungrounded answer"
