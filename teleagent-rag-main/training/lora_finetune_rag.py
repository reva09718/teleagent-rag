"""RAG-aware QLoRA fine-tuning of Llama-3.2-3B-Tele-it on TeleQnA.

This is the KEY improvement over the original lora_finetune.py:
  - Original: trained on (question + options -> answer)  [closed-book]
  - RAG-aware: trained on (context + question + options -> answer)  [open-book]

The model learns to READ and USE retrieved 3GPP context, which should flip
RAG from hurting accuracy (-2%) to helping accuracy (+5-10%).

Runs on a free Google Colab T4 (16 GB) in ~3-4 hours for ~8K examples.
Does retrieval + training in one script — no local data generation needed.

Colab quickstart:
    !git clone https://github.com/THARUN-KUMAR-T/teleagent-rag.git
    %cd teleagent-rag
    !pip install -q "transformers>=4.44" "peft>=0.11" "datasets>=2.20" \\
        "accelerate>=0.33" "bitsandbytes>=0.43" faiss-cpu sentence-transformers pyyaml
    !python training/lora_finetune_rag.py --n 8000 --epochs 2

Output adapter -> training/outputs/lora_adapter_rag  (copy to
data/models/lora_adapter and set models.lightweight.adapter_path in
configs/default.yaml to use it).
"""

import io
import os
import re
import sys
import json
import time
import random
import argparse

import torch
import numpy as np
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
                          TrainingArguments, Trainer, DataCollatorForLanguageModeling)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


TELEQNA_PATH = "data/TeleQnA/extracted/teleqna_parsed.json"
GOLD_RE = re.compile(r"option\s*(\d+)", re.IGNORECASE)


SYSTEM_RAG = (
    "You are a telecom expert answering a multiple-choice question. "
    "Reference material from 3GPP specifications is provided; use it only if "
    "it is relevant to the question, otherwise rely on your own knowledge. "
    "Reply with the correct option number, then a short justification."
)


def build_prompt(system, user, assistant=None):
    """Llama-3 chat format (the Tele tokenizer ships no chat_template)."""
    t = (f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
         f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>")
    if assistant is None:
        return t + "<|start_header_id|>assistant<|end_header_id|>\n\n"
    return t + f"<|start_header_id|>assistant<|end_header_id|>\n\n{assistant}<|eot_id|>"


def load_teleqna(path, n, seed, holdout=500):
    with io.open(path, encoding="utf-8") as f:
        data = json.load(f)
    items = []
    for q in data.values():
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
            "question": q["question"],
            "options": opts,
            "gold": gold,
            "explanation": q.get("explanation", ""),
            "category": q.get("category", "unknown"),
        })
    random.seed(seed)
    random.shuffle(items)
    return items[holdout:holdout + n]


def build_context_text(chunks, max_chunks=4, char_budget=500):
    if not chunks:
        return ""
    parts = []
    for i, chunk in enumerate(chunks[:max_chunks]):
        sec = chunk.get("section_id", "")
        doc = chunk.get("doc", "")
        tag = f"{doc} {sec}".strip()
        header = f"[Source {i+1}]" + (f" ({tag})" if tag else "")
        text = chunk["text"][:char_budget].strip()
        parts.append(f"{header}\n{text}")
    return "\n\n".join(parts)


def retrieve_context(items, top_k=5):
    """Retrieve 3GPP context for each question using the production pipeline.

    Uses BGE-Large (CPU) + FAISS — no GPU needed for this step, so it runs
    fast even on Colab before the T4 is allocated to training.

    Note: we use the BASE BGE model (BAAI/bge-large-en-v1.5) here instead of
    the fine-tuned one, because:
    1. The fine-tuned model (1.3GB) is not in git (too large for the repo)
    2. Base BGE auto-downloads from HuggingFace on Colab
    3. The committed FAISS index was built with base BGE, so it's compatible
    4. For training data quality, base BGE is perfectly fine
    """
    from src.teleagent_rag.ingestion.embedder import Embedder
    from src.teleagent_rag.ingestion.indexer import VectorStore
    from src.teleagent_rag.agents.query_agent import QueryAgent
    import faiss
    import yaml

    print("[*] Loading embedder (CPU) for context retrieval...")
    # Use base BGE — auto-downloads from HuggingFace, compatible with committed index
    embedder = Embedder("BAAI/bge-large-en-v1.5", device="cpu")
    store = VectorStore(
        "data/faiss_indexes/main.index",
        "data/faiss_indexes/main_meta.json",
    )
    store.load()
    qa = QueryAgent()
    print(f"[*] FAISS index loaded: {len(store.metadata)} chunks")

    results = []
    t0 = time.time()
    for i, item in enumerate(items):
        parsed = qa.parse(item["question"])
        query_emb = embedder.embed_query(parsed["search_query"])
        raw = store.search(query_emb, k=top_k)

        sims = (1.0 / (1.0 + np.array([r.get("distance", 1.0) for r in raw])))
        for r, s in zip(raw, sims):
            r["relevance"] = float(s)

        context = build_context_text(raw)
        max_rel = float(max(sims)) if len(sims) > 0 else 0.0

        results.append({
            "question": item["question"],
            "options": item["options"],
            "gold": item["gold"],
            "explanation": item["explanation"],
            "category": item["category"],
            "context": context,
            "relevance": round(max_rel, 3),
            "has_context": max_rel >= 0.40,
        })

        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(items) - i - 1) / rate
            with_ctx = sum(1 for d in results if d["has_context"])
            print(f"  [{i+1}/{len(items)}] {rate:.1f} q/s | "
                  f"with_ctx={with_ctx} | ETA={eta:.0f}s")

    print(f"[*] Context retrieval done in {time.time()-t0:.0f}s")
    return results


def build_text(tok, ex):
    """Build the full training text: system + (context + question) + answer."""
    opts = "\n".join(f"{i+1}. {o}" for i, o in enumerate(ex["options"]))
    gold = ex["gold"]

    context = ex.get("context", "").strip()
    if context and ex.get("has_context", False):
        user = (f"Context from 3GPP specifications:\n{context}\n\n"
                f"Question: {ex['question']}\n\nOptions:\n{opts}")
    else:
        user = f"Question: {ex['question']}\n\nOptions:\n{opts}"

    expl = (" " + ex.get("explanation", "").strip()) if ex.get("explanation") else ""
    assistant = f"Option {gold}: {ex['options'][gold-1]}.{expl}"
    return build_prompt(SYSTEM_RAG, user, assistant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="AliMaatouk/Llama-3.2-3B-Tele-it")
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_len", type=int, default=1536,
                    help="Max sequence length (higher for RAG context)")
    ap.add_argument("--out", default="training/outputs/lora_adapter_rag")
    ap.add_argument("--cache", default="data/TeleQnA/rag_training_data.json",
                    help="Cache file for retrieved context (speeds up reruns)")
    args = ap.parse_args()

    # Step 1: Load TeleQnA questions
    items = load_teleqna(TELEQNA_PATH, args.n, args.seed)
    print(f"[*] Loaded {len(items)} questions from TeleQnA")

    # Step 2: Retrieve context (or load from cache)
    if os.path.exists(args.cache):
        print(f"[*] Loading cached context from {args.cache}")
        with io.open(args.cache, encoding="utf-8") as f:
            training_data = json.load(f)
        training_data = training_data[:args.n]
    else:
        print("[*] Retrieving 3GPP context for each question...")
        training_data = retrieve_context(items, top_k=5)
        os.makedirs(os.path.dirname(args.cache), exist_ok=True)
        with io.open(args.cache, "w", encoding="utf-8") as f:
            json.dump(training_data, f, ensure_ascii=False)
        print(f"[*] Cached to {args.cache}")

    with_ctx = sum(1 for ex in training_data if ex.get("has_context"))
    print(f"[*] With context (RAG): {with_ctx} ({with_ctx/len(training_data):.0%})")
    print(f"    Without context (parametric): {len(training_data)-with_ctx} ({1-with_ctx/len(training_data):.0%})")

    # Step 3: Load model in 4-bit
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"\n[*] Loading {args.model} in 4-bit...")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.print_trainable_parameters()

    # Step 4: Build training dataset
    texts = [build_text(tok, ex) for ex in training_data]

    def tokenize(batch):
        return tok(batch["text"], truncation=True, max_length=args.max_len,
                   add_special_tokens=False)

    ds = Dataset.from_dict({"text": texts}).map(
        tokenize, batched=True, remove_columns=["text"])

    # Step 5: Train
    targs = TrainingArguments(
        output_dir=args.out + "_ckpt",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        num_train_epochs=args.epochs,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,
    )
    trainer = Trainer(
        model=model, args=targs, train_dataset=ds,
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False))
    trainer.train()

    # Step 6: Save
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"\n[*] RAG-aware LoRA adapter saved to {args.out}")
    print("    Copy it to data/models/lora_adapter and set")
    print("    models.lightweight.adapter_path in configs/default.yaml.")


if __name__ == "__main__":
    main()
