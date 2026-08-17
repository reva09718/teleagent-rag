# Technical Documentation — TeleAgent-RAG

## Architecture Overview

TeleAgent-RAG is a multi-agent Retrieval-Augmented Generation system for telecom RAN intelligence. It consists of 4 specialized agents orchestrated in a pipeline with self-correction capabilities.

### Agent Pipeline

```
User Query → [Query Agent] → [Retrieval Agent] → [Generation Agent] → [Verification Agent] → Response
                    ↑                                        │
                    └────── Self-Heal Loop ──────────────────┘
```

### Components

#### 1. Query Agent (`agents/query_agent.py`)
- Intent detection (root cause, configuration, knowledge lookup, comparison)
- Telecom terminology expansion (gNB, EN-DC, RRC, etc.)
- Sub-query decomposition for complex multi-hop questions

#### 2. Retrieval Agent (`agents/retrieval_agent.py`)
- BGE-Large-en-v1.5 embeddings (1024-dim, MIT) — runs on CPU at serve time
- FAISS IndexFlatL2 over 24,286 chunks from 12 Rel-17 specs
- NN Router predicts the query category; when confident (>70%), filters candidates
  to matching document categories before re-ranking
- BGE-Reranker-v2-m3 (on GPU) re-ranks the top-20 candidates to top-5
- Emits a normalized relevance score used for **adaptive retrieval gating**

#### 3. Generation Agent (`agents/generation_agent.py`)
- Llama-3.2-3B-Tele-it in **4-bit NF4** (~2.3 GB), Apache 2.0
- Optional **LoRA adapter** fine-tuned on TeleQnA (`data/models/lora_adapter/`)
- Explicit Llama-3 prompt format with enforced source citation; also answers MCQs
- **Intent-aware prompts:** RCA queries get diagnostic reasoning structure;
  configuration queries get step-by-step parameter guidance

#### 4. Verification Agent (`agents/verification_agent.py`)
- **Claim-level grounding** (RAGAS-style): splits the answer into claims and scores
  each against the retrieved sources, reusing the already-loaded BGE/reranker
- Deterministic, sub-second; no separate LLM judge is loaded
- Faithfulness threshold 0.55 triggers the self-correction loop

#### 5. Anomaly Agent (`agents/anomaly_agent.py`)
- **Semantic alarm matching**: embeds alarm log text, matches against a
  24-pattern O-RAN alarm knowledge base using BGE cosine similarity
- **SpotLight O-RAN integration**: KPI-to-text converter (`ingestion/kpi_to_text.py`)
  bridges numerical O-RAN KPI data (MobiCom 2024) with natural language for
  semantic matching — a novel approach to text-based anomaly detection on real RAN data
- **Structured RCA**: matched alarm patterns + 3GPP troubleshooting context →
  generation agent produces structured root cause analysis
- CLI: `--anomaly "alarm text"` or `--kpi data/oran_alarms/spotlight_sample/radio.csv`

#### 6. Orchestrator (`orchestrator.py`)
- Custom state machine (no LangGraph/external orchestration dependency)
- Adaptive gating: injects spec context only when retrieval relevance is high enough,
  otherwise answers from model knowledge
- Intent-aware: RCA queries trigger extra retrieval for failure-mode context
- Anomaly detection mode: routes alarm inputs through the Anomaly Agent
- Multi-turn conversation memory (last 5 turns)
- Max 3 retry attempts; faithfulness-gated output

### Data Pipeline

#### Document Ingestion (`ingestion/pdf_parser.py`)
- PyMuPDF text extraction + unicode normalization
- Section detection via regex patterns
- **Boilerplate filtering** (`is_boilerplate`) drops ETSI front-matter, tables of
  contents, reference lists and change-history pages (~21% of raw chunks)
- Hierarchical chunking: section-level (≤2048 chars) + paragraph-level (~512 chars)
  with 128-char overlap

#### Spec download (`ingestion/spec_downloader.py`)
- Downloads Rel-17 NR/RAN specs from the ETSI mirror (3gpp.org blocks automated
  access); used to expand the knowledge base from 2 to 12 specs

#### Embedding (`ingestion/embedder.py`)
- BGE-Large-en-v1.5 (335M params, MIT license)
- Normalized embeddings for cosine similarity
- GPU-accelerated batch processing

#### Index (`ingestion/indexer.py`)
- FAISS IndexFlatL2 for exact search (24,286 chunks)
- Metadata (doc, section, level, text) stored alongside vectors
- NN Router classifies queries into 4 categories used for routing/logging

### NN Router (`router/nn_router.py`)
- MLP: 1024 → 256 → 4 (1M params)
- Routes queries to relevant document categories
- When confidence >70%, filters FAISS candidates to matching doc categories
  before re-ranking — prunes irrelevant specs and boosts precision
- Auto-labeled training data from TeleQnA keywords
- Reduces search space by ~40%

### Evaluation
- `evaluation/mcq_benchmark.py` — TeleQnA multiple-choice **accuracy** with an optional
  closed-book (no-RAG) baseline and adaptive-gating ablation
- `evaluation/retrieval_benchmark.py` — **MRR / Top-k accuracy / Recall** via a
  synthetic-question testbed built from the indexed specs
- Latency measured per query end-to-end

### UI (`ui/app.py`)
- Gradio chat interface
- Source citation display
- Faithfulness score visualization
- Example queries included

## Installation

```bash
pip install -r requirements.txt
pip install -e .
python -m src.teleagent_rag.model_loader            # download open-weight models
python -m src.teleagent_rag.cli --query "What is RRC Reconfiguration?"
python -m src.teleagent_rag.cli --mcq --n 150 --baseline   # accuracy benchmark
python -m src.teleagent_rag.cli --ui                # Gradio demo
```

## Docker

```bash
docker compose up
# Access at http://localhost:7860
```

## Tech Stack

| Component | Technology | License |
|-----------|-----------|---------|
| LLM | Llama-3.2-3B-Tele-it (4-bit) | Apache 2.0 |
| Quantization / LoRA | bitsandbytes, PEFT | MIT / Apache 2.0 |
| Embeddings | BGE-Large-en-v1.5 | MIT |
| Re-ranking | BGE-Reranker-v2-m3 | MIT |
| Vector Store | FAISS | MIT |
| API / UI | FastAPI / Gradio | MIT / Apache 2.0 |
| PDF | PyMuPDF / pdfplumber | AGPL / MIT |
