# AI Usage Disclosure — TeleAgent-RAG

This project was built with AI assistance, which the AX Hackathon explicitly
encourages. This file discloses, honestly, which AI tools were used and for what.

## AI Tools Used

| Tool | Purpose |
|------|---------|
| **opencode** (CLI coding agent) | Initial Phase-2 scaffolding (~80% of the first-pass code) |
| **Claude (AI coding assistant)** | Phase-2 hardening: 4-bit quantization, verifier redesign, latency/memory optimization, adaptive retrieval gating, NN Router filtering, anomaly detection agent, SpotLight O-RAN KPI-to-text bridge, intent-aware prompts, conversation memory, MCQ & retrieval benchmarks, LoRA fine-tuning pipeline, RAG-aware training script, and documentation |
| **HuggingFace Transformers / PEFT** | Model loading, 4-bit inference, LoRA fine-tuning |
| **sentence-transformers** | BGE embeddings + cross-encoder reranking |
| **FAISS** | Vector similarity search |

## What AI Helped Build

- Source code in `src/teleagent_rag/` — the 5 agents (Query, Retrieval,
  Generation, Verification, Anomaly), orchestrator, ingestion pipeline,
  NN Router, KPI-to-text converter, evaluation benchmarks, FastAPI, Gradio UI.
- The LoRA fine-tuning pipeline (`training/lora_finetune.py`,
  `training/lora_finetune_rag.py`) and Colab notebook.
- Documentation (`README.md`, `docs/architecture.md`, `docs/ax.md`,
  `docs/finetuning.md`, this file).

## What the Humans Owned

- Problem selection and overall direction.
- Running the LoRA fine-tuning on Colab; validating results.
- All final decisions on architecture, models, and what to ship.
- Reviewing and approving every change.

## What Was NOT AI-Generated (real, external data)

- **TeleQnA** (10,000 MCQs) — downloaded from github.com/netop-team/TeleQnA (MIT).
- **3GPP specifications** (12 Rel-17 specs: TS 38.211/212/213/214, 38.300, 38.321/
  322/323, 38.401/413/423) — downloaded from the ETSI mirror.
- **SpotLight O-RAN dataset** (radio KPIs, platform KPIs, anomaly labels) —
  from github.com/netsys-edinburgh/SpotLight (MobiCom 2024, Microsoft Cambridge).
- **Open-weight models** — Llama-3.2-3B-Tele-it, BGE-Large, BGE-Reranker (HuggingFace).

## What Worked / What Didn't

A detailed, honest account (including failures and lessons) is in
[`docs/ax.md`](docs/ax.md). Highlights:

- **Worked:** 4-bit local inference (54 s → ~5–15 s on a 6 GB GPU), deterministic
  claim-level faithfulness (92.6%), adaptive retrieval gating, NN Router category
  filtering (MRR 0.52 → 0.75), LoRA fine-tuning (MCQ 55.3% → 66.0%), anomaly
  detection with SpotLight O-RAN data (91.6% match accuracy), intent-aware prompts,
  conversation memory.
- **Didn't (and how we handled it):** LangGraph on Windows (→ custom state machine);
  bitsandbytes ≥0.46 vs torch 2.6 (→ pinned 0.45.3); LLM-as-a-judge verifier (→ removed);
  Tele tokenizer has no chat template (→ explicit Llama-3 prompt); broad-benchmark MCQ
  accuracy capped by KB scope (→ adaptive gating + fine-tuning); RAG-aware LoRA training
  with 100% context examples degraded closed-book ability (→ restored closed-book adapter).

## Open-Source Compliance

- All models: Apache 2.0 / MIT (open-weight).
- All libraries: Apache 2.0 / MIT.
- All datasets: MIT / public.
- No proprietary APIs in the runtime; the system runs 100% locally.
- Project license: Apache 2.0.
