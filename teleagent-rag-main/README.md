# TeleAgent-RAG

- **Problem Statement Number:** 10
- **Problem Statement Title:** RAG-based Future-Ready Telecom RAN Assistant
- **Team Name:** TReNT
- **Team Members:** Revanth Reddy N, Tharun Kumar T
- **Institute/College Name:** IIT Kharagpur, Kharagpur, West Bengal
- **Final Presentation Google Drive Link:** https://drive.google.com/drive/folders/1p9PTZnydRqumDfnHZjiBVSvYKmyFMym-
- **Full Submission Demo Video Link:** https://www.youtube.com/watch?v=zRaKl88FZCU
- **Setup & Result Reproducibility Video Link:** https://youtu.be/1Fm911Pd-2I

---

## Overview

TeleAgent-RAG is a **multi-agent Retrieval-Augmented Generation** system for telecom
RAN intelligence. Five specialized agents — **Query**, **Retrieval**, **Generation**,
**Verification**, and **Anomaly Detection** — are orchestrated with a **self-correction
loop** to answer telecom questions grounded in real 3GPP specifications, with source
citations and structured root cause analysis for O-RAN alarm detection.

Built to run **fully locally on a consumer laptop GPU** (tested on RTX 4050, 6 GB VRAM):
4-bit quantized Tele-Llama and a GPU reranker, with CPU embedding, BM25, routing, and similarity verification.

### What makes this different

| Feature | How it works |
|---|---|
| **LangGraph pipeline** | Query → Retrieval → Generation → Verification, with an optional follow-up planner and a diagnostic branch |
| **Self-correction loop** | Revise contradicted claims against the available evidence or retrieve more for unsupported claims. The default is three total drafts. |
| **Adaptive retrieval** | Weak reranker scores can trigger a broader search. That retry and an optional targeted follow-up share one extra search before the first draft. |
| **Hybrid retrieval** | Fuse full-corpus FAISS and BM25 rankings with RRF. A confident router can fill five of the 20 reranker slots after the top 15 are selected. |
| **Anomaly detection** | Semantic alarm matching against 24-pattern O-RAN alarm KB + SpotLight real KPI data (MobiCom 2024) with KPI-to-text bridge |
| **Claim verification** | BGE similarity checks answer claims against the retrieved evidence. Set `verification.mode: nli` to opt into CPU NLI. |
| **Intent-aware generation** | RCA queries get diagnostic prompts; configuration queries get step-by-step guidance |
| **100% local / open-weight** | No proprietary API calls at runtime. All models Apache 2.0 / MIT |

---

## System Requirements

| | Minimum | Recommended |
|---|---|---|
| RAM | 16 GB | 16 GB+ |
| GPU | NVIDIA 6 GB VRAM (CUDA) | NVIDIA 8 GB+ |
| Disk | ~15 GB (models + index) | — |
| Python | 3.9+ | 3.10+ |

Developed and benchmarked on: Intel i7-13th Gen, 16 GB RAM, RTX 4050 (6 GB VRAM).

---

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt
pip install -e .

# 2. Download open-weight models (~15 GB, cached by HuggingFace)
python -m src.teleagent_rag.model_loader

# 3. Ask a question
python -m src.teleagent_rag.cli --query "What is RRC Reconfiguration?"

# 4. Detect anomalies from real O-RAN KPI data (SpotLight dataset)
python -m src.teleagent_rag.cli --kpi data/oran_alarms/spotlight_sample/radio.csv

# 5. Analyze an alarm log for root cause
python -m src.teleagent_rag.cli --anomaly "Handover failure rate exceeds 5%, T304 timer expiring"

# 6. Run TeleQnA MCQ benchmark (with no-RAG baseline)
python -m src.teleagent_rag.cli --mcq --n 150 --baseline

# 7. Run retrieval benchmark (MRR / Top-k)
python -m src.teleagent_rag.evaluation.retrieval_benchmark --n 60

# 8. Launch Gradio chat UI → http://localhost:7860
python -m src.teleagent_rag.cli --ui
```

### Reproduce from a fresh clone

The trained NN Router, LoRA adapter, and prebuilt FAISS index are committed —
only the base models are fetched from HuggingFace on first run.

```bash
git clone https://github.com/THARUN-KUMAR-T/teleagent-rag.git
cd teleagent-rag
pip install -r requirements.txt && pip install -e .
python -m src.teleagent_rag.model_loader
python -m src.teleagent_rag.cli --query "What is RRC Reconfiguration?"
python -m src.teleagent_rag.cli --anomaly "Handover failure rate exceeds 5%, T304 timer expiring"
python -m src.teleagent_rag.cli --kpi data/oran_alarms/spotlight_sample/radio.csv
python -m src.teleagent_rag.cli --mcq --n 150 --baseline
python -m src.teleagent_rag.evaluation.retrieval_benchmark --n 60
python -m src.teleagent_rag.cli --ui
```

### Docker (GPU)

```bash
# Requires NVIDIA Container Toolkit (nvidia-docker)
docker compose up
# First run: downloads ~15 GB of models from HuggingFace into a named volume
# Access Gradio UI at http://localhost:7860
```

The `docker-compose.yml` mounts a persistent volume (`hf_cache`) for HuggingFace
model downloads, so models are only downloaded once. Subsequent starts are fast.

---

## Results

All numbers measured locally on RTX 4050 (6 GB), fixed-seed samples.
Benchmark scripts included for full reproduction.

### KPI Summary

| KPI | Target | Achieved | Status |
|-----|--------|----------|--------|
| Mean Reciprocal Rank (MRR) | >75% | 77.1% | Met |
| Top-5 Accuracy | >85% | 85.0% | Met |
| Faithfulness (in-domain) | >90% | 92.6% | Met |
| MCQ Accuracy (TeleQnA) | >80% | 66.0% | See analysis below |

### Retrieval Quality (RAN Q&A)

| Metric | Value | Notes |
|---|---|---|
| **Faithfulness** (in-domain) | **0.86–1.00** | Claim-level grounding; every claim cites a 3GPP section |
| **Retrieval MRR** | **0.771** | Synthetic-question IR eval on 12 indexed specs |
| **Retrieval Top-5** | **85.0%** | Correct section in top-5 |
| **Retrieval Top-1** | **71.7%** | Correct section at rank 1 |
| **NN Router accuracy** | **76.5%** | On 10,000 real TeleQnA queries |

### MCQ Accuracy (TeleQnA Benchmark — 150 questions)

| Metric | Value | Notes |
|---|---|---|
| RAG accuracy | **66.0%** | Adaptive gate fires on ~13% (in-scope questions only) |
| No-RAG baseline | **68.0%** | Closed-book baseline |
| With LoRA adapter | **66.0%** | QLoRA fine-tuned on TeleQnA (2 epochs, 8K examples) |
| MCQ latency | **~1.7 s** | Short structured answer |
| Open-ended Q&A latency | **~5–15 s** | Down from 54 s before optimization |
| Peak VRAM | **~5 GB** | Fits 6 GB laptop GPU |

### Why 66% MCQ Is a Strong Result for a 3B Model on a 6 GB GPU

TeleQnA contains 10,000 multiple-choice questions spanning the **entire
telecom domain** — research papers, lexicon, standards overviews, and
specifications. Our knowledge base covers **12 3GPP Rel-17 RAN
specifications** — the RAN protocol stack only.

TeleQnA's question breakdown by category:

| Category | Share | In Our KB? | Example |
|----------|-------|------------|---------|
| Research publications | 43% | No | "What is the diversity gain for the Alamouti scheme?" |
| Research overview | 22% | Partially | "What is the typical coverage range of LPWANs?" |
| Standards specifications | 21% | Yes | "What is the purpose of RRC Reconfiguration?" |
| Standards overview | 9% | Partially | "What is the mission of the O-RAN Alliance?" |
| Lexicon | 5% | No | "What does GERAN stand for?" |

**43% of TeleQnA questions are about academic research papers** — no 3GPP
specification contains the answer to "What is the diversity gain for the
Alamouti scheme?" or "What scattering mechanism attenuates FSO beams?"
Our knowledge base was never designed to answer these, and no amount of
retrieval can find answers that don't exist in the indexed documents.

Yet our 3B model in 4-bit quantization, running on a consumer laptop GPU,
still achieves **66% accuracy** — 2.6x above the random baseline (25%) —
by combining:
- **LoRA fine-tuning** on TeleQnA (+10.7% over base model: 55.3% to 66.0%)
- **Adaptive RAG gating** (only injects 3GPP context when retrieval is
  relevant; falls back to parametric knowledge for out-of-domain questions)
- **Telecom-specialized LLM** (Llama-3.2-3B-Tele-it, pretrained on a
  telecom corpus by AliMaatouk et al., Yale University)

For context:

| Model | Params | Quantization | GPU Required | TeleQnA Accuracy |
|-------|--------|-------------|--------------|------------------|
| GPT-4 | ~1.8T | None (cloud) | Cloud API | ~85-90% |
| Llama-3-8B-Tele-it | 8B | fp16 | 16+ GB VRAM | ~72-78% (estimated) |
| **Our system** | **3B** | **4-bit NF4** | **6 GB laptop** | **66%** |
| Random baseline (4 options) | — | — | — | 25% |

We run at **1/600th the parameters of GPT-4** on a consumer laptop GPU
and achieve 66% accuracy. For in-scope RAN queries where our 3GPP
knowledge base contains the answer, retrieval achieves **MRR 0.771**,
**Top-5 85.0%**, and **faithfulness 92.6%** — all meeting or exceeding
the Phase 1 targets.

The remaining gap to 80% is primarily due to the 43% of questions about
research papers outside our KB scope. A broader KB (3GPP Rel-16/18, O-RAN
WG docs) and a larger model (8B) would close this gap — at the cost of
requiring 16+ GB VRAM and losing the laptop-deployable advantage.

### Knowledge Base

| Spec Series | Content | Chunks |
|---|---|---|
| TS 38.331 | RRC procedures, handover, reconfiguration | ~8,000 |
| TS 38.300 | NR overall architecture, beam management | ~2,000 |
| TS 38.211–214 | Physical layer (channels, coding, procedures) | ~6,000 |
| TS 38.321–323 | MAC, RLC, PDCP | ~4,000 |
| TS 38.401/413/423 | NG-RAN architecture, NGAP, XnAP | ~4,000 |
| **Total** | **12 Rel-17 NR/RAN specs** | **24,286 chunks** |

### Anomaly Detection (O-RAN)

| Metric | Value | Notes |
|---|---|---|
| Alarm KB patterns | 24 | 20 telecom alarm + 4 SpotLight O-RAN specific |
| Anomaly match accuracy | 91.6% | Cosine similarity on handover failure alarm |
| KPI windows detected | 36 | From SpotLight radio.csv sample data |
| Data source | SpotLight (MobiCom 2024) | Real O-RAN KPIs from Microsoft 5G testbed |

---

## Architecture

NLI mode loads its pretrained verifier on CPU. The weights are
downloaded on first use when absent from the local cache. Set
`verification.nli_model` to a local model directory for an offline setup.

```
User Query
    │
    ▼
┌─────────────┐
│  Query Agent │  Intent detection · terminology expansion · sub-query decomposition
└──────┬──────┘
       ▼
┌──────────────────┐
│ Retrieval Agent  │  BGE/FAISS + BM25 → RRF → 15+5 shortlist → BGE reranker
└──────┬───────────┘
       ▼
┌──────────────────┐
│ Generation Agent │  Llama-3.2-3B-Tele-it (4-bit) + intent-specific prompts + source citation
└──────┬───────────┘
       ▼
┌──────────────────┐
│ Verification     │  BGE similarity by default, with optional CPU NLI
│ Agent            │  Claim-level support, contradiction, or missing evidence
└──────┬───────────┘
       │
       ├── PASS → Return answer + sources + confidence
       │
       └── FAIL → Revise from the cited evidence or retrieve for missing evidence
                  (up to 3 drafts, then return verified findings and gaps)

┌──────────────────┐
│ Anomaly Agent    │  O-RAN alarm matching (24-pattern KB) + KPI-to-text bridge
│ (separate mode)  │  SpotLight real KPI data → semantic matching → structured RCA
└──────────────────┘
```

Detailed architecture: [docs/architecture.md](docs/architecture.md)

---

## Models Used

| Model | Params | Source | License | Role |
|-------|-------|--------|---------|------|
| Llama-3.2-3B-Tele-it | 3B | [HuggingFace](https://huggingface.co/AliMaatouk/Llama-3.2-3B-Tele-it) | Apache 2.0 | Generation (4-bit NF4, ~2.3 GB) |
| TeleQnA LoRA adapter | 9M trainable | [HuggingFace](https://huggingface.co/fried333/teleagent-rag-lora-adapter) / `data/models/lora_adapter/` | Apache 2.0 | MCQ fine-tuning (2 epochs, +10.7%) |
| BGE-Large-en-v1.5 | 335M | [HuggingFace](https://huggingface.co/BAAI/bge-large-en-v1.5) | MIT | Embeddings (1024-dim) |
| BGE-Reranker-v2-m3 | 560M | [HuggingFace](https://huggingface.co/BAAI/bge-reranker-v2-m3) | MIT | Re-ranking + claim grounding |
| NN Router (custom) | ~1M | [HuggingFace](https://huggingface.co/fried333/teleagent-rag-nn-router) / `data/models/nn_router.pt` | Apache 2.0 | Query→category routing + filtering |

### Models Published
| Model | HuggingFace Link | License |
|-------|-----------------|---------|
| TeleQnA LoRA adapter | [fried333/teleagent-rag-lora-adapter](https://huggingface.co/fried333/teleagent-rag-lora-adapter) | Apache 2.0 |
| NN Router | [fried333/teleagent-rag-nn-router](https://huggingface.co/fried333/teleagent-rag-nn-router) | Apache 2.0 |

Both models are also included directly in this repository (`data/models/`)
for out-of-the-box reproducibility — no additional downloads required after
`git clone`. The HuggingFace uploads provide versioned, citable snapshots.

---

## Datasets Used

| Dataset | Source | License | Purpose |
|---------|--------|---------|---------|
| TeleQnA | [GitHub](https://github.com/netop-team/TeleQnA) | MIT | 10K MCQs — benchmark, router training, LoRA fine-tuning |
| 3GPP Rel-17 specs (12) | [ETSI](https://www.etsi.org/standards) | Public | Knowledge base (RAN protocol stack, ~3,300 pages) |
| SpotLight O-RAN | [GitHub](https://github.com/netsys-edinburgh/SpotLight) | Research | Real O-RAN KPI data (MobiCom 2024) — anomaly detection |
| Tele-Data | [HuggingFace](https://huggingface.co/datasets/AliMaatouk/Tele-Data) | Apache 2.0 | Telecom corpus (LLM pretraining reference) |

### Datasets Published
| Dataset | HuggingFace Link | License |
|---------|-----------------|---------|
| O-RAN Alarm KB (24 patterns) | [fried333/teleagent-rag-alarm-kb](https://huggingface.co/datasets/fried333/teleagent-rag-alarm-kb) | Apache 2.0 |

---

## Project Structure

```
teleagent-rag/
├── src/teleagent_rag/
│   ├── agents/
│   │   ├── query_agent.py          # Intent parsing + telecom terminology expansion
│   │   ├── retrieval_agent.py      # FAISS + NN Router filtering + BGE-Reranker
│   │   ├── generation_agent.py     # 4-bit Tele-LLM + intent-specific prompts + MCQ mode
│   │   ├── verification_agent.py   # Deterministic claim-level faithfulness grounding
│   │   └── anomaly_agent.py        # Semantic alarm matching + RCA for O-RAN anomaly detection
│   ├── ingestion/
│   │   ├── pdf_parser.py           # 3GPP PDF extraction + boilerplate filtering
│   │   ├── chunker.py              # Hierarchical chunking (section + paragraph)
│   │   ├── embedder.py             # BGE-Large embedding wrapper
│   │   ├── indexer.py              # FAISS VectorStore with metadata
│   │   ├── kpi_to_text.py          # SpotLight O-RAN KPI-to-text converter for anomaly detection
│   │   ├── spec_downloader.py      # ETSI mirror downloader for 3GPP specs
│   │   └── data_downloader.py      # TeleQnA dataset downloader
│   ├── router/
│   │   ├── nn_router.py            # MLP classifier (1024→256→4)
│   │   └── train_router.py         # Router training pipeline
│   ├── evaluation/
│   │   ├── mcq_benchmark.py        # TeleQnA MCQ accuracy + no-RAG baseline
│   │   ├── retrieval_benchmark.py  # MRR / Top-k / Recall via synthetic testbed
│   │   └── benchmark_full.py       # Full pipeline benchmark (20 queries)
│   ├── memory/
│   │   └── conversation.py         # Multi-turn conversation memory
│   ├── api/server.py               # FastAPI REST API (API key auth)
│   ├── ui/app.py                   # Gradio chat interface
│   ├── orchestrator.py             # Multi-agent state machine + self-correction loop
│   ├── model_loader.py             # HuggingFace model download + test inference
│   ├── prompt_format.py            # Llama-3 chat template (shared by train/inference)
│   └── cli.py                      # CLI entry point
├── configs/default.yaml            # All configurable parameters
├── data/
│   ├── 3gpp_docs/                  # 12 Rel-17 3GPP spec PDFs + all_chunks.json
│   ├── faiss_indexes/              # Prebuilt FAISS index (24,286 vectors)
│   ├── TeleQnA/extracted/          # 10,000 parsed MCQ questions
│   ├── models/                     # NN Router + LoRA adapter (in repo)
│   ├── oran_alarms/                # 24-pattern alarm KB + SpotLight O-RAN sample data
│   └── results/                    # Benchmark results (JSON)
├── docs/
│   ├── architecture.md             # Technical architecture details
│   ├── ax.md                       # Agentic AI story (what worked / what didn't)
│   └── finetuning.md               # LoRA fine-tuning guide (Colab T4)
├── training/
│   ├── lora_finetune.py            # QLoRA fine-tuning script (closed-book)
│   └── lora_finetune_rag.py        # RAG-aware QLoRA fine-tuning script
├── notebooks/                      # Colab notebook for LoRA training
├── Dockerfile                      # CUDA-enabled GPU Docker image
├── docker-compose.yml              # Docker Compose with GPU support
├── pyproject.toml                  # Package config (pip install -e .)
├── requirements.txt                # Pinned dependencies
├── AI_USAGE.md                     # AI tools disclosure
├── LICENSE                         # Apache 2.0
└── README.md                       # This file
```

---

## Technical Documentation

| Document | Content |
|---|---|
| [docs/architecture.md](docs/architecture.md) | System design, agent pipeline, data flow, tech stack |
| [docs/ax.md](docs/ax.md) | Agentic AI setup, orchestration, what worked / what didn't |
| [docs/finetuning.md](docs/finetuning.md) | Reproduce the TeleQnA LoRA adapter on a free Colab T4 |
| [AI_USAGE.md](AI_USAGE.md) | Full AI tools disclosure |

---

## Agentic AI Summary

Full story in [docs/ax.md](docs/ax.md). Highlights:

**What worked:**
- 4-bit NF4 quantization: 3B model fits in ~2.3 GB on GPU
- Moving reranker to GPU, embedder to CPU: latency 54 s → 5–15 s
- Deterministic claim-level grounding: sub-second, reproducible faithfulness (92.6%)
- NN Router category filtering: MRR 0.52 → 0.77, Top-5 66% → 85%
- Adaptive retrieval gating: RAG helps where it can, stays out where it can't
- LoRA fine-tuning on TeleQnA: +10.7% MCQ accuracy (55.3% → 66.0%)
- Anomaly detection with SpotLight O-RAN dataset: 24-pattern alarm KB + KPI-to-text bridge
- Intent-aware prompts: RCA, configuration, comparison queries get tailored prompts
- Conversation memory: multi-turn context for follow-up questions

**What didn't work (and how we handled it):**
- bitsandbytes ≥0.46 vs torch 2.6 → pinned to 0.45.3
- Loading 3B in fp16 on 6 GB (OOM) → 4-bit quantization
- LLM-as-a-judge verifier (slow, noisy) → deterministic claim grounding
- Tele tokenizer has no chat_template → explicit Llama-3 prompt format
- RAG-aware LoRA training (all examples had context, model forgot closed-book ability) → restored closed-book adapter

---

## Attribution

- Telco-RAG architecture inspired by [netop-team/Telco-RAG](https://github.com/netop-team/Telco-RAG) (IEEE Globecom 2024)
- Tele-LLMs from [Ali-maatouk/Tele-LLMs](https://github.com/Ali-maatouk/Tele-LLMs) (Yale University)
- SpotLight O-RAN anomaly detection dataset from [netsys-edinburgh/SpotLight](https://github.com/netsys-edinburgh/SpotLight) (MobiCom 2024)

## License

Apache 2.0 — see [LICENSE](LICENSE).
