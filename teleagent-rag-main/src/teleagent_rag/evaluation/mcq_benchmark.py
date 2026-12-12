"""MCQ accuracy benchmark on the real TeleQnA dataset.

Measures the headline metric judges expect: does the system pick the correct
option? Reports overall accuracy, per-category accuracy, and latency. With
--baseline it also runs a closed-book (no-RAG) pass so you can show how much
retrieval actually helps.

Usage:
    PYTHONPATH=src python -m teleagent_rag.evaluation.mcq_benchmark --n 100 --baseline
"""

import io
import os
import re
import json
import time
import random
import argparse

from ..orchestrator import TeleAgentRAG

TELEQNA_PATH = "data/TeleQnA/extracted/teleqna_parsed.json"
GOLD_RE = re.compile(r"option\s*(\d+)", re.IGNORECASE)


def load_questions():
    with io.open(TELEQNA_PATH, encoding="utf-8") as f:
        data = json.load(f)
    items = []
    for key, q in data.items():
        if "question" not in q or "answer" not in q:
            continue
        opts = [q[k] for k in sorted(q) if re.fullmatch(r"option \d+", k)]
        m = GOLD_RE.search(q["answer"])
        if not opts or not m:
            continue
        gold = int(m.group(1))
        if not (1 <= gold <= len(opts)):
            continue
        items.append({
            "id": key.split()[-1],
            "question": q["question"],
            "options": opts,
            "gold": gold,
            "category": q.get("category", "unknown"),
        })
    return items


def run(n=100, seed=42, baseline=False, category=None, top_k=5,
        gate=0.62, out="data/results/mcq_benchmark.json"):
    items = load_questions()
    if category:
        items = [it for it in items if it["category"] == category]
    random.seed(seed)
    random.shuffle(items)
    sample = items[:n]

    print("=" * 64)
    print(f"  TeleAgent-RAG — MCQ Accuracy Benchmark ({len(sample)} questions)")
    print("=" * 64)

    rag = TeleAgentRAG("configs/default.yaml")
    rag.load_index()

    results = []
    for i, it in enumerate(sample, 1):
        t0 = time.time()
        parsed = rag.query_agent.parse(it["question"])
        chunks = rag.retrieval_agent.retrieve(parsed["search_query"], top_k=top_k)
        # Adaptive RAG: only inject context when retrieval is relevant enough,
        # otherwise answer closed-book (prevents out-of-domain context from
        # distracting the model on a benchmark broader than our KB).
        relevance = rag.retrieval_agent.max_relevance(chunks)
        used_rag = relevance >= gate
        ctx = chunks if used_rag else None
        pred = rag.generation_agent.answer_mcq(it["question"], it["options"], ctx)
        latency = time.time() - t0

        row = {
            "question": it["question"][:120],
            "category": it["category"],
            "gold": it["gold"],
            "pred_rag": pred,
            "correct_rag": pred == it["gold"],
            "relevance": round(relevance, 3),
            "used_rag": used_rag,
            "latency": round(latency, 2),
        }
        if baseline:
            row["pred_base"] = rag.generation_agent.answer_mcq(
                it["question"], it["options"], None)
            row["correct_base"] = row["pred_base"] == it["gold"]
        results.append(row)

        if i % 10 == 0 or i == len(sample):
            acc = sum(r["correct_rag"] for r in results) / len(results)
            print(f"  [{i}/{len(sample)}] running RAG acc={acc:.1%}")

    summary = _summarize(results, baseline)
    _print_summary(summary, baseline)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with io.open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f,
                  ensure_ascii=False, indent=2)
    print(f"\n[*] Saved to {out}")
    return summary


def _summarize(results, baseline):
    n = len(results)
    acc_rag = sum(r["correct_rag"] for r in results) / n
    avg_lat = sum(r["latency"] for r in results) / n
    by_cat = {}
    for r in results:
        c = r["category"]
        by_cat.setdefault(c, {"n": 0, "rag": 0, "base": 0})
        by_cat[c]["n"] += 1
        by_cat[c]["rag"] += int(r["correct_rag"])
        if baseline:
            by_cat[c]["base"] += int(r.get("correct_base", False))
    for c in by_cat:
        d = by_cat[c]
        d["acc_rag"] = round(d["rag"] / d["n"], 4)
        if baseline:
            d["acc_base"] = round(d["base"] / d["n"], 4)
    used = sum(int(r.get("used_rag", True)) for r in results)
    summary = {
        "n": n,
        "accuracy_rag": round(acc_rag, 4),
        "avg_latency_s": round(avg_lat, 2),
        "rag_used_rate": round(used / n, 4),
        "by_category": by_cat,
    }
    if baseline:
        summary["accuracy_baseline"] = round(
            sum(r["correct_base"] for r in results) / n, 4)
    return summary


def _print_summary(s, baseline):
    print("\n" + "=" * 64)
    print(f"  RESULTS ({s['n']} questions)")
    print("=" * 64)
    print(f"  RAG Accuracy:       {s['accuracy_rag']:.1%}")
    if baseline:
        print(f"  Baseline (no-RAG):  {s['accuracy_baseline']:.1%}")
        delta = s["accuracy_rag"] - s["accuracy_baseline"]
        print(f"  RAG lift:           {delta:+.1%}")
    print(f"  Avg Latency:        {s['avg_latency_s']:.2f}s")
    print(f"  RAG used (gate):    {s['rag_used_rate']:.0%} of questions")
    print("\n  By category:")
    for c, d in sorted(s["by_category"].items(), key=lambda x: -x[1]["n"]):
        line = f"    {c:24s} n={d['n']:3d}  RAG={d['acc_rag']:.0%}"
        if baseline:
            line += f"  base={d['acc_base']:.0%}"
        print(line)
    print("=" * 64)


def main():
    ap = argparse.ArgumentParser(description="TeleQnA MCQ accuracy benchmark")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--baseline", action="store_true",
                    help="also run closed-book (no-RAG) baseline")
    ap.add_argument("--category", type=str, default=None)
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--gate", type=float, default=0.62,
                    help="relevance gate for adaptive RAG (0 disables gating)")
    ap.add_argument("--out", type=str, default="data/results/mcq_benchmark.json")
    args = ap.parse_args()
    run(n=args.n, seed=args.seed, baseline=args.baseline,
        category=args.category, top_k=args.top_k, gate=args.gate, out=args.out)


if __name__ == "__main__":
    main()
