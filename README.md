# TeleAgent-RAG
### Resource-efficient agentic RAG for telecom network intelligence

A local retrieval-augmented generation system for 5G Radio Access Network (RAN) question answering, troubleshooting and KPI-driven root cause analysis. The upgraded implementation combines hybrid search, neural reranking, LangGraph orchestration and bounded answer verification on consumer GPU hardware.

**Status:** research prototype, not a production network controller. This fork preserves the original contributors' implementation and evaluation artifacts.

## Problem statement

Samsung ennovateX AX Hackathon 2026 — PS10: **RAG-based Future-Ready Telecom RAN Assistant**.

Telecom engineers must interpret lengthy, interconnected 3GPP specifications, diagnose alarms and correlate network performance indicators. General-purpose LLMs can confuse protocol identifiers, invent parameter values or lack traceable evidence. The objective is a local assistant that retrieves relevant standards, answers technical questions with sources, and proposes diagnostic steps without proprietary inference APIs.

The implementation supports technical knowledge lookup, configuration guidance, troubleshooting and anomaly analysis.

## System architecture

```mermaid
flowchart TD
    PDFs["3GPP Release 17 PDFs"] --> Parse["PDF extraction and cleaning"]
    Parse --> Chunk["Section / paragraph chunks + metadata"]
    Chunk --> Dense["BGE embeddings / FAISS"]
    Chunk --> Sparse["BM25 keyword index"]
    User["Question"] --> Query["Intent classification + terminology expansion"]
    Query --> Retrieval["Hybrid retrieval: RRF + neural routing"]
    Dense --> Retrieval
    Sparse --> Retrieval
    Retrieval --> Rank["Cross-encoder reranker"]
    Rank --> Decision{"Evidence / follow-up decision"}
    Decision -->|"Weak evidence or missing fact: bounded search"| Retrieval
    Decision -->|"Proceed"| Generate["Quantized Tele-Llama + LoRA"]
    Rank -->|"Exact glossary match"| End["Answer + sources"]
    KPI["Alarm or KPI CSV"] --> Symptoms["Threshold rules / KPI-to-text"]
    Symptoms --> Match["Semantic alarm matching + spec retrieval"]
    Match --> Generate
    Generate --> Verify{"Claim verification"}
    Verify -->|"Missing evidence: bounded retry"| Retrieval
    Verify -->|"Revision needed: bounded retry"| Generate
    Verify -->|"Pass or stop condition"| End
```

The [LangGraph orchestrator](teleagent-rag-main/src/teleagent_rag/orchestrator.py) manages shared state, conditional edges and retries. Normal questions allow up to three drafts; diagnostic requests use one verification pass. The diagram is a conceptual overview, not a literal graph export.

## Implementation and design decisions

| Stage | Implementation | Rationale |
|---|---|---|
| Ingestion | PDF extraction, section/paragraph chunking and source metadata | Preserve technical context and traceability |
| Dense retrieval | BGE-Large-en-v1.5, 1024-dimensional embeddings, FAISS | Match semantically related questions and passages |
| Sparse retrieval | BM25 | Preserve exact timer names, protocol fields and specification identifiers |
| Fusion | Reciprocal Rank Fusion (RRF), k=60 | Combine rankings without calibrating incompatible raw scores |
| Routing | PyTorch MLP, 1024 → 256 → 4 | Reuse query embeddings for lightweight category prediction |
| Shortlisting | Top 15 global results plus 5 flexible category-aware slots | Avoid losing evidence through hard category filtering |
| Reranking | BGE-Reranker-v2-m3, up to 20 candidates, top 5 retained | Improve fine-grained relevance without scoring the entire corpus jointly |
| Adaptive retrieval | Widen search below 0.50 top reranker score; optional targeted LLM follow-up | Recover missing evidence within one shared extra-search budget before the first draft |
| Generation | Llama-3.2-3B-Tele-it, intent-aware prompts, 4-bit NF4, QLoRA adapter | Domain adaptation and resource-efficient local inference |
| Verification | BGE claim similarity by default; optional CPU NLI | Flag potential unsupported or contradictory claims; neither mode guarantees correctness |
| Orchestration | LangGraph state and conditional edges | Inspectable routing and bounded retries |
| Memory | Recent conversation turns | Resolve contextual follow-up questions |
| Diagnostics | KPI thresholds, text conversion, 24-pattern alarm matching and specification retrieval | Reuse RAG for numerical network observations |
| Deployment | FastAPI, Gradio, CLI, CUDA Docker | Multiple local interfaces and reproducible environment |

The five specialized agents are software components, not five independent LLMs. The reported configuration runs the generator and reranker on GPU and embeddings, BM25, routing and default verification on CPU.

### Offline knowledge base and model adaptation

The offline pipeline extracts and chunks 12 Release 17 specifications, embeds 24,892 passages and builds a FAISS index with associated metadata. BM25 complements vector similarity for exact terminology. RRF combines the candidate rankings; the cross-encoder jointly processes each shortlisted query/passage pair.

The generation model uses 4-bit NF4 quantization and a roughly 9M-trainable-parameter LoRA adapter trained on closed-book TeleQnA MCQs. An earlier RAG-aware fine-tuning experiment reportedly degraded closed-book ability, so the closed-book adapter was restored. The runtime supplies retrieved passages in the prompt; it does not update model weights.

### Models and datasets

| Resource | Role |
|---|---|
| [Tele-Llama 3B](https://huggingface.co/AliMaatouk/Llama-3.2-3B-Tele-it) | Telecom-specialized generator |
| [BGE-Large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5) | Dense embeddings |
| [BGE-Reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Cross-encoder reranking |
| [TeleQnA](https://github.com/netop-team/TeleQnA) | MCQs for model adaptation and evaluation |
| [3GPP / ETSI](https://www.etsi.org/standards) | Release 17 knowledge base |
| [SpotLight](https://github.com/netsys-edinburgh/SpotLight) | O-RAN KPI samples |
| [LoRA adapter](https://huggingface.co/fried333/teleagent-rag-lora-adapter), [router](https://huggingface.co/fried333/teleagent-rag-nn-router), [alarm KB](https://huggingface.co/datasets/fried333/teleagent-rag-alarm-kb) | Original project artifacts |

## Evaluation results

All numbers below are inherited upstream results, not independently reproduced measurements. Reported hardware: RTX 4050 laptop GPU (6 GB VRAM), 16 GB RAM. Timings exclude model and index loading.

### Retrieval

| Metric | Result |
|---|---:|
| Indexed specifications | 12 |
| Indexed chunks | 24,892 |
| Mean reciprocal rank (60 synthetic questions) | 0.771 |
| Top-5 hit rate (60 synthetic questions) | 85% |

### Paired TeleQnA accuracy

| Sample | RAG | Closed-book |
|---|---:|---:|
| Random 50 | 33/50 (66.0%) | 34/50 (68.0%) |
| All 58 | 39/58 (67.2%) | 40/58 (69.0%) |
| Standards category | 12/18 (66.7%) | 12/18 (66.7%) |
| Confirmed indexed evidence | 8/11 (72.7%) | 9/11 (81.8%) |

The samples overlap. Both arms use the same model and greedy MCQ decoding; the full verification loop is excluded. Retrieval helped six questions and hurt seven in the 58-question pilot. **No accuracy improvement is established.**

### Short answers and grounding

| Metric | Count |
|---|---:|
| Correct answers | 12/25 |
| Valid citation numbers | 5/25 |
| Support in cited source previews | 1/25 |
| Correct and supported | 1/25 |
| Accepted by runtime similarity verifier | 25/25 |

These AI-reviewed judgments await human telecom expert validation. Source previews are truncated. Acceptance by the runtime verifier does not establish factual accuracy.

### Latency

| Workload | n | p50 | p95 |
|---|---:|---:|---:|
| Closed-book MCQ | 58 | 0.77 s | 0.90 s |
| Hybrid RAG MCQ | 58 | 2.02 s | 2.16 s |
| Full LangGraph short answer | 25 | 27.63 s | 43.19 s |

See [evaluation protocol](teleagent-rag-main/docs/evaluation.md), [paired results](teleagent-rag-main/data/results/pilot/paired.json), [short answers](teleagent-rag-main/data/results/pilot/short_answers.json) and [grades](teleagent-rag-main/data/results/pilot/grades.csv).

## Getting started

The application is in `teleagent-rag-main/`. Original setup recommends Python 3.10+, 16 GB RAM, an NVIDIA CUDA GPU with at least 6 GB VRAM and approximately 15 GB disk space for models and index. Initial model downloads require internet access.

```bash
git clone https://github.com/snigdhareddyyyy-droid/TeleAgent-RAG.git
cd TeleAgent-RAG/teleagent-rag-main
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m src.teleagent_rag.model_loader
python -m src.teleagent_rag.cli --query "What is RRC Reconfiguration?"
```

On Windows, use the appropriate virtual environment activation script.

```bash
# Alarm diagnosis
python -m src.teleagent_rag.cli --anomaly "Handover failure rate exceeds 5%, T304 timer expiring"

# KPI analysis
python -m src.teleagent_rag.cli --kpi data/oran_alarms/spotlight_sample/radio.csv

# Gradio interface (localhost:7860)
python -m src.teleagent_rag.cli --ui

# Reproduce evaluation
python -m src.teleagent_rag.evaluation.paired both
python -m src.teleagent_rag.evaluation.retrieval_benchmark --n 60

# Docker alternative (NVIDIA Container Toolkit required)
docker compose up
```

Configuration: [configs/default.yaml](teleagent-rag-main/configs/default.yaml). Optional NLI mode requires local model weights for offline operation.

## Repository structure

| Module | Responsibility |
|---|---|
| [orchestrator.py](teleagent-rag-main/src/teleagent_rag/orchestrator.py) | LangGraph state, transitions and retries |
| [agents/](teleagent-rag-main/src/teleagent_rag/agents/) | Query processing, retrieval, generation, verification and diagnostics |
| [ingestion/](teleagent-rag-main/src/teleagent_rag/ingestion/) | PDF parsing, chunking, indexing and KPI preprocessing |
| [router/](teleagent-rag-main/src/teleagent_rag/router/) | Neural category routing |
| [training/](teleagent-rag-main/training/) | LoRA and RAG-aware fine-tuning experiments |
| [evaluation/](teleagent-rag-main/src/teleagent_rag/evaluation/) | Retrieval, paired MCQ and short-answer benchmarks |
| [Original project README](teleagent-rag-main/README.md) | Detailed setup, submission details, artifacts and references |

## Limitations and proposed improvements

- Retrieval can surface related but incorrect clauses: investigate adjacent-chunk and identifier-aware context selection.
- Prompt truncation can remove decisive evidence: select relevant passage windows rather than fixed prefixes.
- Similarity verification can accept contradictions: evaluate optional NLI and explicit citation/numerical checks against independent labels.
- Expand evaluation beyond small synthetic and AI-reviewed pilots; add blinded expert review and leakage checks.
- KPI detection relies on thresholds and semantic alarm matching: measure precision and recall on labeled windows before claiming detection performance.
- Evaluate mixed-context fine-tuning, retrieval ablations and latency optimizations.

These are proposed next steps, not implemented results.

## Attribution and license

This repository is a fork of [reva09718/teleagent-rag](https://github.com/reva09718/teleagent-rag/tree/teleagent-rag-upgrades). Original submission: Team TReNT, Revanth Reddy N and Tharun Kumar T (IIT Kharagpur). Original code, model artifacts and reported experiments are credited to their contributors; this README documents the inherited implementation.

[Original demo](https://www.youtube.com/watch?v=zRaKl88FZCU) · [Reproducibility video](https://youtu.be/1Fm911Pd-2I) · [AI usage disclosure](teleagent-rag-main/AI_USAGE.md).

Code license: [Apache 2.0](teleagent-rag-main/LICENSE). External models, specifications and datasets retain their respective terms.
