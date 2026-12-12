"""Model-free checks for the frozen evaluation and scoring rules."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from teleagent_rag.evaluation.paired import (
    answer, check_sources, latency, metrics, paired_case, read_cases, sample_questions,
)


def test_fixed_scope_and_sources():
    metadata = json.loads(Path("data/faiss_indexes/main_meta.json").read_text(encoding="utf-8"))
    cases = read_cases("scope.csv")
    short = read_cases("short_answers.csv")
    assert len(short) == 25
    check_sources(short + cases, metadata)
    scope = {c["id"]: c for c in cases}
    items = sample_questions(scope)
    ids = {item["id"] for item in items}
    assert len(ids) == len(items) == 58
    assert len(ids.intersection(scope)) == 11
    assert all(case["expected"] and case["question"] for case in short)


@pytest.mark.parametrize("output, expected", [("2.", 2), ("Option 2: B", 2), ("", None), ("0", None),
                                              ("3", None), ("1 or 2", None)])
def test_mcq_no_option_one_fallback(output, expected):
    agent = SimpleNamespace(complete=lambda *args, **kwargs: output)
    assert answer(agent, {"question": "Q", "options": ["a", "b"]}) == (expected, output)


def test_paired_metrics():
    rows = [{"gold": 1, "rag": 1, "base": 2, "rag_s": 1, "base_s": 1},
            {"gold": 2, "rag": None, "base": 2, "rag_s": 3, "base_s": 1}]
    result = metrics(rows)
    assert result["wins"] == result["losses"] == 1
    assert result["rag"]["accuracy"] == .5
    assert result["rag"]["invalid"] == 1
    assert latency(rows, "rag_s") == {"p50_s": 2, "p95_s": 2.9}


@pytest.mark.parametrize("score, passes", [(0.5, 1), (None, 1), (0.49, 2)])
@pytest.mark.parametrize("base_first", [True, False])
@pytest.mark.parametrize("anchor, visible", [("prefix", True), ("answer", False)])
def test_paired_conditions(score, passes, base_first, anchor, visible):
    calls, prompts = [], []

    def retrieve(query, **kwargs):
        assert query == "expanded" and kwargs["keyword_query"] == "Q"
        calls.append(kwargs.get("broaden", False))
        return [{"index": 7, "text": "prefix answer"}]

    def complete(system, prompt, max_new_tokens):
        prompts.append((system, prompt, max_new_tokens))
        return "1"

    rag = SimpleNamespace(
        query_agent=SimpleNamespace(parse=lambda question: {"search_query": "expanded"}),
        retrieval_agent=SimpleNamespace(retrieve=retrieve, max_relevance=lambda *a, **k: score),
        generation_agent=SimpleNamespace(complete=complete, _build_context=lambda *a, **k: "prefix"),
        top_k=5, relevance_gate=.5,
    )
    item = {"id": "a", "question": "Q", "options": ["a", "b"], "gold": 1, "category": "test"}
    row = paired_case(rag, item, {"anchor": anchor}, base_first=base_first)
    assert calls == [False, True][:passes]
    assert row["anchor_top5"] and row["anchor_prompt"] == visible
    if not base_first:
        prompts.reverse()
    assert prompts[0][0] == prompts[1][0] and prompts[0][2] == prompts[1][2] == 8
    assert prompts[1][1].endswith(prompts[0][1]) and "prefix" not in prompts[0][1]


def test_grades_require_matching_evidence_and_valid_citations():
    from teleagent_rag.evaluation.grade import answer_hash, summarize

    row = {"id": "a", "answer": "A [Source 1]", "sources": [{"text": "A"}], "latency_s": 2}
    grade = {"id": "a", "answer_hash": answer_hash(row), "correct": "1",
             "supported": "1", "reason": "cites the answer"}
    assert summarize([row], [grade])["both"] == 1
    row["answer"] = "A"
    with pytest.raises(ValueError, match="different response"):
        summarize([row], [grade])
    grade["answer_hash"] = answer_hash(row)
    with pytest.raises(ValueError, match="valid citation"):
        summarize([row], [grade])
    grade["supported"] = "0"
    assert summarize([row], [grade])["correct"] == 1
    assert summarize([row], [grade])["both"] == 0
