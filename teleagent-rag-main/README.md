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
| **Self-correction loop** | The default similarity check can trigger another draft. Optional NLI can request a revision for contradictions. The limit is three drafts. |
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
python -m src.teleagent_rag.evaluation.paired paired

# 7. Run retrieval benchmark (MRR / Top-k)
python -m src.teleagent_rag.evaluation.retrieval_benchmark --n 60

# 8. Launch Gradio chat UI → http://localhost:7860
python -m src.teleagent_rag.cli --ui
```

### Reproduce from a fresh clone

The trained NN Router, LoRA adapter, and prebuilt FAISS index are committed —
only the base models are fetched from HuggingFace on first run.

```bash
git clone --branch teleagent-rag-upgrades https://github.com/reva09718/teleagent-rag.git
cd teleagent-rag/teleagent-rag-main
pip install -r requirements.txt && pip install -e .
python -m src.teleagent_rag.model_loader
python -m src.teleagent_rag.cli --query "What is RRC Reconfiguration?"
python -m src.teleagent_rag.cli --anomaly "Handover failure rate exceeds 5%, T304 timer expiring"
python -m src.teleagent_rag.cli --kpi data/oran_alarms/spotlight_sample/radio.csv
python -m src.teleagent_rag.evaluation.paired paired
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

### Paired TeleQnA pilot

Retrieval helped on six questions and hurt on seven. On the 11 questions with
confirmed evidence, it helped on two and hurt on three. This small pilot
does not establish an accuracy gain. One miss came from retrieving the wrong
bit value, another from cutting off the right passage, and one from a reply
without an option number.

| Sample | RAG | Closed-book | RAG alone correct | Closed-book alone correct |
|---|---:|---:|---:|---:|
| Random 50 | 33/50 (66.0%) | 34/50 (68.0%) | 4 | 5 |
| All 58 including eight targeted additions | 39/58 (67.2%) | 40/58 (69.0%) | 6 | 7 |
| Standards specifications category | 12/18 (66.7%) | 12/18 (66.7%) | 4 | 4 |
| Confirmed in the indexed specs | 8/11 (72.7%) | 9/11 (81.8%) | 2 | 3 |

The rows overlap. Scope was assigned from [reference passages](data/evaluation/scope.csv)
before inference. The category includes questions beyond the indexed NR specs.
The same 4-bit Tele-Llama 3B and LoRA answered both ways with greedy decoding.
This paired MCQ test isolates adding context and excludes the answer-verification loop.
The [raw results](data/results/pilot/paired.json) include predictions and retrieved metadata rows.

The LoRA adapter was trained on closed-book MCQs, so added context may have hurt performance, especially when retrieval supplied misleading evidence such as the rule for bit 0 on a question about bit 1.

### Independent short-answer checks

On [25 AI-curated questions](data/evaluation/short_answers.csv), **12/25** answers were
correct, **5/25** had valid citation numbers, **1/25** had support in the
cited source previews, and **1/25** passed both checks. BGE similarity accepted all 25 final drafts, including the incorrect RRCRelease answer.
These are AI-reviewed pilot judgments pending expert review. The runtime BGE score
was excluded from grading. Review the [answers](data/results/pilot/short_answers.json)
and [individual judgments](data/results/pilot/grades.csv).

### Laptop latency

| Workload | n | p50 | p95 |
|---|---:|---:|---:|
| Closed-book MCQ | 58 | 0.77 s | 0.90 s |
| Hybrid MCQ including retrieval | 58 | 2.02 s | 2.16 s |
| Short-answer LangGraph queries including retries | 25 | 27.63 s | 43.19 s |

RTX 4050 Laptop GPU (6 GB), 4-bit NF4 generation with the local LoRA, CUDA BGE
reranker, CPU BGE embeddings and four PyTorch CPU threads. Times exclude model
and index loading. Short answers use similarity verification, no conversation
context and up to three drafts. An earlier interactive session shared the GPU for most of the MCQs and was closed before the short-answer run.

```bash
python -m src.teleagent_rag.evaluation.paired both
python -m src.teleagent_rag.evaluation.grade data/results/pilot/short_answers.json data/results/pilot/grades.csv
```

See the [evaluation protocol](docs/evaluation.md) for sample selection, prompt limits,
failure analysis, grading instructions and how to reproduce the results.

### Historical runs

- [Legacy gated MCQ](data/results/mcq_benchmark.json) scored 13/20 with gating and 14/20 closed-book. Only two questions received context.
- [Earlier open-ended RRC benchmark](data/results/benchmark.json) recorded five queries averaging 82.98 s, with p50 of 67.93 s and p95 of 132.55 s. Its similarity scores cannot establish answer correctness.
- [Synthetic retrieval](data/results/retrieval_benchmark.json) measured MRR 0.771 and 85% top-five hits on 60 questions generated from indexed chunks. This measures retrieval on that synthetic sample only.

### Knowledge base and alarms

The prebuilt index contains 24,892 chunks from 12 Rel-17 specifications.

| Specs | Subject | Chunks |
|---|---|---:|
| TS 38.331 | RRC | 6,743 |
| TS 38.300 | NR overview | 1,741 |
| TS 38.211–214 | Physical layer | 6,440 |
| TS 38.321–323 | MAC, RLC and PDCP | 2,353 |
| TS 38.401/413/423 | NG-RAN architecture, NGAP and XnAP | 7,615 |

Alarm matching compares input text with 24 patterns. A cosine score for one
alarm describes similarity. Detection precision and recall on labeled SpotLight
windows remain unmeasured here.

---

## Architecture

### LangGraph workflow

The [orchestrator](src/teleagent_rag/orchestrator.py) compiles one graph for
`query()` and `detect_anomaly()`. Both paths share the same 4-bit Tele-Llama
generator and verification agent.

```mermaid
flowchart TD
    START([Start])
    query["Query Agent<br/>Identify intent and expand terms"]
    retrieval["Retrieval Agent<br/>Hybrid search and reranking"]
    plan_follow_up{"Plan follow-up<br/>Is a fact missing?"}
    anomaly["Anomaly Agent<br/>Match alarms and gather evidence"]
    generation["Generation Agent<br/>Draft answer or diagnosis"]
    verification{"Verification Agent<br/>Check claims against evidence"}
    END([Finish])

    START -->|Question| query
    START -->|Alarm or KPI| anomaly
    query --> retrieval
    retrieval -->|Exact glossary match| END
    retrieval -->|Weak score, widen once| retrieval
    retrieval -->|Multi-part or troubleshooting| plan_follow_up
    plan_follow_up -->|New search query| retrieval
    plan_follow_up -->|No useful follow-up| generation
    retrieval -->|Direct answer or retry complete| generation
    anomaly -->|Diagnostic prompt| generation
    generation --> verification
    verification -->|Need more evidence| retrieval
    verification -->|Revise with current evidence| generation
    verification -->|Passed, draft limit or diagnostic| END
```

- **Retrieval** combines BGE/FAISS and BM25 with reciprocal rank fusion. A confident router can reserve five of 20 reranker slots after the first 15. An exact glossary match skips generation and verification.
- **Before the first draft**, a reranker score below 0.50 triggers a broader search. This takes priority over the optional LLM follow-up. They share one extra search, after which generation proceeds even if evidence remains weak.
- **Verification** uses BGE similarity by default. Normal questions allow up to three drafts. Retries skip planning. Alarm and KPI diagnoses get one verification pass.
- **After the graph finishes**, the orchestrator saves one conversation turn and returns the answer, sources and verification status.

Optional NLI verification runs on CPU. Set `verification.mode` to `nli` and point
`verification.nli_model` to a local model directory for offline use. Otherwise,
the verifier downloads missing weights on first use.

Detailed architecture: [docs/architecture.md](docs/architecture.md)

---

## Models Used

| Model | Params | Source | License | Role |
|-------|-------|--------|---------|------|
| Llama-3.2-3B-Tele-it | 3B | [HuggingFace](https://huggingface.co/AliMaatouk/Llama-3.2-3B-Tele-it) | Apache 2.0 | Generation (4-bit NF4, ~2.3 GB) |
| TeleQnA LoRA adapter | 9M trainable | [HuggingFace](https://huggingface.co/fried333/teleagent-rag-lora-adapter) / `data/models/lora_adapter/` | Apache 2.0 | MCQ fine-tuning |
| BGE-Large-en-v1.5 | 335M | [HuggingFace](https://huggingface.co/BAAI/bge-large-en-v1.5) | MIT | Embeddings (1024-dim) |
| BGE-Reranker-v2-m3 | 560M | [HuggingFace](https://huggingface.co/BAAI/bge-reranker-v2-m3) | MIT | Re-ranking + claim grounding |
| NN Router (custom) | ~1M | [HuggingFace](https://huggingface.co/fried333/teleagent-rag-nn-router) / `data/models/nn_router.pt` | Apache 2.0 | Category-aware shortlisting |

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
│   │   ├── retrieval_agent.py      # FAISS + BM25 + RRF + 15+5 shortlist + BGE reranking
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
│   │   ├── paired.py               # Paired MCQs and short-answer pilot
│   │   ├── grade.py                # Summarize independent grades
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
│   ├── faiss_indexes/              # Prebuilt FAISS index (24,892 vectors)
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
- The GPU reranker shares the laptop GPU with the generator. BGE embeddings run on CPU.
- Weak reranker scores below 0.50 can trigger a broader search. The planner shares this single extra search. Weak evidence can still reach generation.
- The 15+5 router policy preserves the first 15 hybrid results across categories.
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
