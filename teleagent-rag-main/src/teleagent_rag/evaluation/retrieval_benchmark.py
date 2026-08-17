"""Retrieval-quality benchmark: MRR, Top-k Accuracy, Recall.

TeleQnA has no passage-level relevance labels, so these retrieval metrics are
measured on a test set built from the indexed specs themselves: for a sample of
real spec chunks, the LLM writes a question answerable from that chunk, and we
check whether the pipeline (BGE -> FAISS -> NN Router -> reranker) retrieves the
*source section* near the top.

Ground truth = the (doc, section_id) the question was generated from.

Caveat: questions are generated from the source text, so they share some wording
with it -> scores are mildly optimistic vs. organic user queries (standard
limitation of synthetic IR evaluation).

Usage:
    PYTHONPATH=src python -m teleagent_rag.evaluation.retrieval_benchmark --n 80
"""

import io
import os
import re
import json
import random
import argparse

import torch

from ..orchestrator import TeleAgentRAG
from ..prompt_format import build_prompt
from ..ingestion.pdf_parser import is_boilerplate

SECTION_RE = re.compile(r"^\d+(\.\d+)+$")  # dotted numeric section ids only


def _sample_chunks(meta, n, seed):
    """Pick clean, content-bearing paragraph chunks with a real dotted section id."""
    cands = [m for m in meta
             if m.get("level") == "paragraph"
             and m.get("section_id") and SECTION_RE.match(str(m["section_id"]))
             and len(m.get("text", "")) > 300
             and m.get("text", "").count(".") >= 2          # has sentences
             and not is_boilerplate(m["text"])]
    random.seed(seed)
    random.shuffle(cands)
    return cands[:n]


def _valid_question(q):
    if not q or len(q) < 15 or len(q) > 240:
        return False
    low = q.lower()
    if "3gpp text" in low or low.startswith("answer"):
        return False
    return "?" in q


def _gen_question(rag, text, retries=2):
    """Use the generation LLM to write one question answerable from the text.

    Returns a validated question string, or "" if generation keeps failing.
    """
    system = ("You are given an excerpt from a 3GPP technical specification. Write "
              "exactly ONE specific question that a telecom engineer would ask and "
              "that is directly and fully answered by this excerpt. Mention the "
              "concrete entity/procedure. Output only the question ending in '?'.")
    user = f"Excerpt:\n{text[:700]}\n\nOne question:"
    prompt = build_prompt(system, user)
    tok = rag.generation_agent.tokenizer
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(
        rag.generation_agent.model.device)
    for attempt in range(retries + 1):
        with torch.no_grad():
            out = rag.generation_agent.model.generate(
                **enc, max_new_tokens=48,
                do_sample=(attempt > 0), temperature=(0.7 if attempt > 0 else None),
                top_p=(0.9 if attempt > 0 else None),
                pad_token_id=tok.pad_token_id,
                eos_token_id=rag.generation_agent._eot_ids)
        q = tok.decode(out[0, enc["input_ids"].shape[1]:],
                       skip_special_tokens=True).strip().split("\n")[0].strip()
        # keep only up to the first question mark
        if "?" in q:
            q = q[:q.index("?") + 1]
        if _valid_question(q):
            return q
    return ""


def run(n=80, seed=7, k=5, out="data/results/retrieval_benchmark.json"):
    rag = TeleAgentRAG("configs/default.yaml")
    rag.load_index()
    meta = rag.vector_store.metadata

    # Oversample candidates; skip ones the generator can't make a clean question for.
    sample = _sample_chunks(meta, n * 3, seed)
    print("=" * 64)
    print(f"  Retrieval Benchmark — target {n} queries (top_k={k})")
    print("=" * 64)

    rows = []
    for src in sample:
        if len(rows) >= n:
            break
        gold = (src["doc"], str(src["section_id"]))
        q = _gen_question(rag, src["text"])
        if not q:
            continue
        results = rag.retrieval_agent.retrieve(q, top_k=k)

        rank = 0
        relevant_hits = 0
        for j, r in enumerate(results, 1):
            if (r.get("doc"), str(r.get("section_id"))) == gold:
                relevant_hits += 1
                if rank == 0:
                    rank = j
        rr = 1.0 / rank if rank else 0.0
        rows.append({
            "gold_doc": gold[0], "gold_section": gold[1],
            "question": q[:120],
            "rank": rank, "rr": rr,
            "hit_top1": rank == 1,
            "hit_topk": rank != 0,
            "recall_k": relevant_hits,
        })
        if len(rows) % 10 == 0:
            mrr = sum(x["rr"] for x in rows) / len(rows)
            topk = sum(x["hit_topk"] for x in rows) / len(rows)
            print(f"  [{len(rows)}/{n}] MRR={mrr:.3f} Top{k}={topk:.1%}")

    n_eval = len(rows)
    summary = {
        "n": n_eval, "k": k,
        "MRR": round(sum(x["rr"] for x in rows) / n_eval, 4),
        "top1_accuracy": round(sum(x["hit_top1"] for x in rows) / n_eval, 4),
        "topk_accuracy": round(sum(x["hit_topk"] for x in rows) / n_eval, 4),
        "recall_at_k": round(sum(x["recall_k"] for x in rows) / n_eval, 4),
    }
    print("\n" + "=" * 64)
    print(f"  RESULTS ({n_eval} queries)")
    print("=" * 64)
    print(f"  MRR:             {summary['MRR']:.3f}")
    print(f"  Top-1 Accuracy:  {summary['top1_accuracy']:.1%}")
    print(f"  Top-{k} Accuracy:  {summary['topk_accuracy']:.1%}")
    print(f"  Recall@{k} (avg relevant chunks retrieved): {summary['recall_at_k']:.2f}")
    print("=" * 64)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with io.open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": rows}, f,
                  ensure_ascii=False, indent=2)
    print(f"[*] Saved to {out}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Retrieval MRR/Top-k/Recall benchmark")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default="data/results/retrieval_benchmark.json")
    args = ap.parse_args()
    run(n=args.n, seed=args.seed, k=args.k, out=args.out)


if __name__ == "__main__":
    main()
