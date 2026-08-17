"""QLoRA fine-tuning of Llama-3.2-3B-Tele-it on TeleQnA.

Designed to run on a free Google Colab T4 (16 GB). Trains a small LoRA adapter
that teaches the model to pick the correct multiple-choice option (and briefly
justify it), which improves TeleQnA MCQ accuracy. The base weights stay frozen
and 4-bit quantized, so memory stays well within a T4.

Colab quickstart (see docs/finetuning.md for the full walkthrough):
    !pip install -q "transformers>=4.44" "peft>=0.11" "datasets>=2.20" \
        "accelerate>=0.33" "bitsandbytes>=0.43" trl
    !python training/lora_finetune.py --n 8000 --epochs 1

Output adapter -> training/outputs/lora_adapter  (copy to data/models/lora_adapter
and set models.lightweight.adapter_path in configs/default.yaml to use it).
"""

import io
import os
import re
import json
import random
import argparse

import torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
                          TrainingArguments, Trainer, DataCollatorForLanguageModeling)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

GOLD_RE = re.compile(r"option\s*(\d+)", re.IGNORECASE)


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
        items.append({"question": q["question"], "options": opts, "gold": gold,
                      "explanation": q.get("explanation", "")})
    random.seed(seed)
    random.shuffle(items)
    # Reserve a holdout set (matches the benchmark seed so you can compare fairly).
    return items[holdout:holdout + n]


SYSTEM = ("You are a telecom expert answering a multiple-choice question. "
          "Reply with the correct option number, then a short justification.")


def build_prompt(system, user, assistant=None):
    """Llama-3 chat format (the Tele tokenizer ships no chat_template)."""
    t = (f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
         f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>")
    if assistant is None:
        return t + "<|start_header_id|>assistant<|end_header_id|>\n\n"
    return t + f"<|start_header_id|>assistant<|end_header_id|>\n\n{assistant}<|eot_id|>"


def build_text(tok, ex):
    opts = "\n".join(f"{i+1}. {o}" for i, o in enumerate(ex["options"]))
    gold = ex["gold"]
    expl = (" " + ex["explanation"].strip()) if ex["explanation"] else ""
    user = f"Question: {ex['question']}\n\nOptions:\n{opts}"
    assistant = f"Option {gold}: {ex['options'][gold-1]}.{expl}"
    return build_prompt(SYSTEM, user, assistant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="AliMaatouk/Llama-3.2-3B-Tele-it")
    ap.add_argument("--data", default="data/TeleQnA/extracted/teleqna_parsed.json")
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--out", default="training/outputs/lora_adapter")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"[*] Loading {args.model} in 4-bit...")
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

    items = load_teleqna(args.data, args.n, args.seed)
    print(f"[*] Training examples: {len(items)}")
    texts = [build_text(tok, ex) for ex in items]

    def tokenize(batch):
        # text already contains <|begin_of_text|>, so don't add it again.
        return tok(batch["text"], truncation=True, max_length=args.max_len,
                   add_special_tokens=False)

    ds = Dataset.from_dict({"text": texts}).map(
        tokenize, batched=True, remove_columns=["text"])

    targs = TrainingArguments(
        output_dir=args.out + "_ckpt",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=args.epochs,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
    )
    trainer = Trainer(
        model=model, args=targs, train_dataset=ds,
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False))
    trainer.train()

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"[*] LoRA adapter saved to {args.out}")
    print("    Copy it to data/models/lora_adapter and set "
          "models.lightweight.adapter_path in configs/default.yaml.")


if __name__ == "__main__":
    main()
