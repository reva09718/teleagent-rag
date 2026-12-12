"""Paired, fixed-scope TeleQnA pilot and independent short-answer evaluation."""

import argparse
import csv
import json
import random
import re
from pathlib import Path
from time import perf_counter

import numpy as np

DATA = Path("data/evaluation")
SYSTEM = (
    "You are a telecom expert answering a multiple-choice question. "
    "Use any relevant reference material if provided. "
    "Reply with ONLY the option number of the best answer."
)


def read_cases(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Missing or duplicate cases in {name}")
    return rows


def check_sources(cases, metadata):
    for case in cases:
        chunk = metadata[int(case["metadata_row"])]
        doc = case["source"].split()[0].replace(".", "")
        if doc not in chunk["doc"] or not contains(chunk["text"], case["anchor"]):
            raise ValueError(f"Reference changed for {case['id']}")


def contains(text, anchor):
    return anchor.casefold() in " ".join(text.split()).casefold()


def sample_questions(scope):
    from .mcq_benchmark import load_questions

    items = load_questions()
    random.Random(42).shuffle(items)
    pool = {item["id"]: item for item in items[:500]}
    if not scope.keys() <= pool.keys():
        raise ValueError("Scope list outside the seed-42 training script holdout")
    sample = items[:50]
    ids = {row["id"] for row in sample}
    return sample + [pool[key] for key in scope if key not in ids]


def answer(agent, item, context=""):
    options = "\n".join(f"{i}. {value}" for i, value in enumerate(item["options"], 1))
    prompt = f"Question: {item['question']}\n\nOptions:\n{options}\n\nAnswer (number only):"
    if context:
        prompt = f"Context from 3GPP specifications:\n{context}\n\n{prompt}"
    raw = agent.complete(SYSTEM, prompt, max_new_tokens=8)
    choice = re.match(r"(?:option\s*)?(\d+)(?=$|[.):])", raw.strip(), re.I)
    if choice and 1 <= int(choice[1]) <= len(item["options"]):
        return int(choice[1]), raw
    return None, raw


def paired_case(rag, item, reference, base_first):
    question = item["question"]
    row = {key: item[key] for key in ("id", "question", "category", "gold")}
    row["in_scope"] = reference is not None
    context = ""
    for arm in (("base", "rag") if base_first else ("rag", "base")):
        start = perf_counter()
        if arm == "rag":
            query = rag.query_agent.parse(question)["search_query"]
            chunks = rag.retrieval_agent.retrieve(query, top_k=rag.top_k, keyword_query=question)
            score = rag.retrieval_agent.max_relevance(chunks, default=None)
            row["broadened"] = score is not None and score < rag.relevance_gate
            if row["broadened"]:
                chunks = rag.retrieval_agent.retrieve(
                    query, top_k=rag.top_k, keyword_query=question, broaden=True
                ) or chunks
            context = rag.generation_agent._build_context(chunks, max_chunks=4, char_budget=500)
        row[arm], row[arm + "_raw"] = answer(rag.generation_agent, item, context if arm == "rag" else "")
        row[arm + "_s"] = round(perf_counter() - start, 4)
    row["retrieved"] = [int(c["index"]) for c in chunks]
    if reference:
        anchor = reference["anchor"]
        row["anchor_top5"] = any(contains(c["text"], anchor) for c in chunks)
        row["anchor_prompt"] = contains(context, anchor)
    return row


def latency(rows, key):
    p50, p95 = np.percentile([row[key] for row in rows], [50, 95])
    return {"p50_s": round(float(p50), 3), "p95_s": round(float(p95), 3)}


def metrics(rows):
    result = {"n": len(rows)}
    for arm in ("rag", "base"):
        count = sum(row[arm] == row["gold"] for row in rows)
        result[arm] = {"correct": count, "accuracy": round(count / len(rows), 4),
                       "invalid": sum(row[arm] is None for row in rows),
                       **latency(rows, arm + "_s")}
    result["wins"] = sum(r["rag"] == r["gold"] != r["base"] for r in rows)
    result["losses"] = sum(r["base"] == r["gold"] != r["rag"] for r in rows)
    return result


def paired(rag):
    cases = read_cases("scope.csv")
    check_sources(cases, rag.vector_store.metadata)
    scope = {c["id"]: c for c in cases}
    rows = []
    for i, item in enumerate(sample_questions(scope)):
        rows.append(paired_case(rag, item, scope.get(item["id"]), i % 2 == 0))
        if len(rows) % 5 == 0:
            print(f"{len(rows)} pairs complete", flush=True)
    groups = {"overall": rows, "random_50": rows[:50],
              "standards": [r for r in rows if r["category"] == "Standards specifications"],
              "in_scope": [r for r in rows if r["in_scope"]]}
    return {"summary": {k: metrics(v) for k, v in groups.items()}, "results": rows}


def short_answers(rag, path):
    cases = read_cases("short_answers.csv")
    check_sources(cases, rag.vector_store.metadata)
    rows = []
    for case in cases:
        start = perf_counter()
        question = case["question"] + " Answer in one short sentence with a [Source N] citation."
        result = rag.query(question, use_memory=False)
        elapsed = perf_counter() - start
        rows.append({"id": case["id"], "answer": result.answer, "sources": result.sources,
                     "attempts": result.attempts, "latency_s": round(elapsed, 4),
                     "similarity_pass": result.faithful})
        print(f"{case['id']} {elapsed:.1f}s", flush=True)
        path.write_text(json.dumps({"results": rows}, indent=2), encoding="utf-8")
    return {"summary": {"n": len(rows), **latency(rows, "latency_s")}, "results": rows}


def main():
    import torch
    from ..orchestrator import TeleAgentRAG

    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["paired", "short_answers", "both"])
    parser.add_argument("--out", type=Path, default=Path("data/results/local"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    rag = TeleAgentRAG()
    rag.load_index()
    if (not hasattr(rag.generation_agent.model, "peft_config")
            or rag.retrieval_agent.reranker is None or rag.retrieval_agent.router is None
            or rag.vector_store.keyword_index is None):
        raise RuntimeError("The benchmark requires the adapter, reranker, router and BM25")
    for name in ("paired", "short_answers"):
        if args.suite not in (name, "both"):
            continue
        path = args.out / f"{name}.json"
        report = paired(rag) if name == "paired" else short_answers(rag, path)
        report["device"] = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
        report["model"] = rag.generation_agent.model_name
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(report["summary"], flush=True)


if __name__ == "__main__":
    main()
