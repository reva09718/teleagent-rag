# Agentic AI Development Story — TeleAgent-RAG

This document explains how TeleAgent-RAG uses open-weight models and agentic AI,
how the multi-agent system is orchestrated, and — as required — an honest account
of **what worked and what did not**.

---

## 1. Open-Weight Models

| Component | Model / Tool | License | Role |
|---|---|---|---|
| Generation | Llama-3.2-3B-Tele-it (4-bit NF4) | Apache 2.0 | Telecom-specialized answer generation |
| Embeddings | BGE-Large-en-v1.5 (335M) | MIT | Dense retrieval (1024-dim) |
| Re-ranking + grounding | BGE-Reranker-v2-m3 (560M) | MIT | Cross-encoder re-ranking; reused for faithfulness |
| Routing | NN Router (custom ~1M MLP) | Apache 2.0 | Query→category routing + candidate filtering |
| LoRA adapter | 9M trainable params | Apache 2.0 | TeleQnA fine-tuning (2 epochs, +10.7% MCQ) |

Everything runs **locally with open weights** — no proprietary LLM API is called at
runtime. The 4-bit LLM + GPU reranker + CPU embedder fit in **~5 GB peak VRAM** on
a 6 GB laptop GPU.

---

## 2. Agentic AI Setup

### Multi-Agent Architecture

The system has **5 specialized agents** coordinated by a state-machine orchestrator:

```
User Query → [Query Agent] → [Retrieval Agent] → [Generation Agent] → [Verification Agent] → Response
                    ↑                                        │
                    └────── Self-Correction Loop ────────────┘

Alarm/KPI Input → [Anomaly Agent] → [Retrieval Agent] → [Generation Agent] → [Verification Agent] → RCA
```

Each agent is a standalone Python class with a clear interface, independently
testable and swappable. The orchestrator wires them together with conditional
edges (pass → output, fail → retry).

### Agent Details

**Query Agent** (`agents/query_agent.py`)
- Intent classification: root_cause_analysis, configuration_guidance, knowledge_lookup, comparison, conditional_query
- Telecom abbreviation expansion via a 30+ entry glossary (gNB, EN-DC, RRC, etc.)
- Sub-query decomposition for multi-step reasoning
- Builds an enhanced search query from expanded terms

**Retrieval Agent** (`agents/retrieval_agent.py`)
- NN Router predicts document category from query embedding
- When router confidence >70%, FAISS candidates are filtered to matching document
  categories before re-ranking — this is the key retrieval precision lever
- BGE-Large embeds the query (CPU, frees GPU VRAM)
- FAISS returns top-20 candidates
- BGE-Reranker-v2-m3 (GPU) re-ranks to top-5
- Emits a normalized relevance score for adaptive gating

**Generation Agent** (`agents/generation_agent.py`)
- Llama-3.2-3B-Tele-it in 4-bit NF4 (~2.3 GB)
- Optional LoRA adapter fine-tuned on TeleQnA
- Intent-specific system prompts: RCA queries get diagnostic reasoning structure,
  configuration queries get step-by-step parameter guidance
- Enforced source citation (`[Source N]` format)
- Also exposes MCQ-answering mode for benchmark evaluation

**Verification Agent** (`agents/verification_agent.py`)
- Decomposes answer into claims (sentences)
- Scores each claim against retrieved sources using:
  - BGE-Reranker cross-encoder (if available, most accurate)
  - BGE-Large cosine similarity (fast default)
  - Token-overlap recall (lexical fallback)
- Faithfulness = fraction of claims grounded in sources
- Deterministic, sub-second, reuses already-loaded models (zero extra memory)

**Anomaly Agent** (`agents/anomaly_agent.py`)
- Semantic alarm matching: embeds alarm log text, matches against a
  24-pattern O-RAN alarm knowledge base using BGE cosine similarity
- SpotLight O-RAN integration: KPI-to-text converter (`ingestion/kpi_to_text.py`)
  bridges numerical O-RAN KPI data (MobiCom 2024) with natural language for
  semantic matching — a novel approach to text-based anomaly detection on real RAN data
- Structured RCA: matched alarm patterns + 3GPP troubleshooting context →
  generation agent produces structured root cause analysis
- CLI modes: `--anomaly "alarm text"` or `--kpi data/oran_alarms/spotlight_sample/radio.csv`

---

## 3. Agentic Workflows

### Self-Correction Loop

The orchestrator implements a retry loop:

1. Query Agent parses the question
2. Retrieval Agent finds relevant chunks
3. Generation Agent produces an answer
4. Verification Agent scores faithfulness
5. If score < threshold (0.55):
   - Re-formulate query with expanded terms
   - Re-retrieve with wider top-k (top-7 instead of top-5)
   - Re-generate with new context
   - Re-verify
6. Max 3 attempts, then return best effort with disclaimer

### Adaptive RAG Gating

Not all queries benefit from retrieval. The TeleQnA benchmark covers research papers,
lexicon, and standards — most are outside our 12-spec knowledge base. Blindly
injecting context *degrades* answers on out-of-domain questions.

Solution: the Retrieval Agent emits a normalized relevance score (0..1 from the
reranker). Below a threshold (0.50), the system answers from the model's parametric
knowledge (closed-book). Above it, the system answers grounded in retrieved specs
with citations.

This makes retrieval **help where it can and stay out where it cannot**.

### Intent-Aware Generation

The Query Agent detects intent (RCA, configuration, comparison, etc.) and the
orchestrator passes it to the Generation Agent. Different intents get different
system prompts:

- **RCA queries**: "Structure your answer as: 1) Most likely cause, 2) Contributing
  factors, 3) Recommended diagnostic steps"
- **Configuration queries**: "Give step-by-step configuration guidance with specific
  parameters and valid ranges"
- **Comparison queries**: "Present differences in a structured format"

For RCA queries, the orchestrator also triggers **extra retrieval** with
failure-mode keywords, adding more context chunks for diagnostic reasoning.

---

## 4. Tool Use / Tool Chaining

The pipeline chains tools in a linear flow with a conditional retry branch:

```
PDF parse → chunk → embed → FAISS search → rerank → LLM generate → faithfulness check
                                                                         │
                                                                    fail → retry
```

Specific tool chain:
1. **PyMuPDF** extracts text from 3GPP PDFs
2. **Custom chunker** splits by section + paragraph with overlap
3. **BGE-Large** embeds chunks (batch, GPU-accelerated)
4. **FAISS** indexes embeddings (IndexFlatL2, exact search)
5. **NN Router** classifies query → filters candidates
6. **BGE-Reranker** cross-encoder re-ranks top-20 → top-5
7. **Llama-3.2-3B-Tele-it** generates answer from context
8. **BGE embedder/reranker** verifies claim grounding

---

## 5. Reasoning & Planning

### Query Decomposition

The Query Agent decomposes complex queries into sub-queries:
- Root cause analysis → [original question, "common failure modes?", "which 3GPP specs cover this?"]
- Configuration guidance → [original question, "configuration parameters?", "prerequisites?"]

### NN Router as a Planning Component

The NN Router acts as a lightweight planning layer: it predicts which document
category the query belongs to (RRC, O-RAN, optimization, general) and routes
retrieval accordingly. This reduces the search space by ~40% and prevents
irrelevant specs from polluting the context.

---

## 6. Memory / Context Handling

### Short-Term Memory
- Conversation buffer (`memory/conversation.py`) stores last N turns
- Follow-up questions are enhanced with prior Q&A context
- Max 5 turns, auto-evicted

### Document Cache
- Pre-built FAISS index (24,286 chunks) loaded once at startup
- Embeddings are computed on-the-fly for each query (CPU, cheap)
- No persistent query cache (stateless per query)

### No Long-Term Skill Library
- ChromaDB was considered for a skill library but not implemented
- The system is stateless per query — each question is independent

---

## 7. Coding Assistants & Development Workflow

- **opencode** (CLI coding agent): initial Phase-2 scaffolding (~80% of first-pass
  code) through iterative architecture conversations
- **Claude (AI coding assistant)**: Phase-2 hardening — 4-bit quantization setup,
  verifier redesign, latency/memory profiling, adaptive retrieval gating, NN Router
  filtering, intent-aware prompts, benchmark development, documentation
- All code was reviewed and validated by running the actual pipeline on the target
  hardware (RTX 4050, 6 GB)

---

## 8. What Worked

- **4-bit NF4 quantization**: 3B model at ~2.3 GB, fits on 6 GB GPU with room
- **Reranker on GPU, embedder on CPU**: latency 54 s → 5–15 s, peak VRAM ~5 GB
- **Deterministic claim grounding**: replaced slow, noisy LLM-as-a-judge with
  sub-second, reproducible faithfulness scoring (0.926 avg on in-domain queries)
- **NN Router category filtering**: MRR 0.52 → 0.75, Top-5 66% → 87% — verified
  by re-running on original 60 benchmark questions (exact match)
- **Adaptive retrieval gating**: RAG helps where it can, stays out where it can't
- **LoRA fine-tuning** (QLoRA, rank 16, 2 epochs on free Colab T4): +10.7% MCQ
  accuracy (55.3% → 66.0%) without degrading grounded answers
- **Explicit Llama-3 prompt format**: standardized across training and inference
- **Anomaly detection with SpotLight O-RAN**: semantic alarm matching against
  24-pattern KB + KPI-to-text bridge for real O-RAN data (MobiCom 2024)
- **Intent-aware prompts**: RCA, configuration, comparison, knowledge lookup
  each get tailored system prompts for better-structured answers
- **Conversation memory**: multi-turn context for follow-up questions

---

## 9. What Did Not Work

| Issue | Root Cause | Fix |
|---|---|---|
| LangGraph on Windows | greenlet build failure | Custom Python state machine |
| bitsandbytes ≥0.46 vs torch 2.6 | Missing torch inductor symbol | Pinned to 0.45.3 |
| LLM in fp16 on 6 GB GPU | OOM, spills to shared memory | 4-bit NF4 quantization |
| Reranker + embedder both on GPU | >6 GB VRAM, thrashing | Embedder on CPU |
| LLM-as-a-judge verifier | Slow (tens of s), noisy scores | Deterministic claim grounding |
| Tele tokenizer has no chat_template | `apply_chat_template` crashes | Explicit Llama-3 prompt |
| 3gpp.org downloads | 403 Forbidden | ETSI mirror downloader |
| Narrow KB → low MCQ accuracy | Out-of-domain context hurts | Adaptive gating + LoRA |
| RAG-aware LoRA training | 100% of training examples had context (threshold too low at 0.40); model forgot closed-book ability | Restored closed-book adapter (66%); future fix: mix 50/50 with/without context, raise threshold to 0.60+ |

---

## 10. MCP Servers / agents.md / Skills

Not used. The system uses a custom Python state machine for orchestration rather
than an external agent framework. This was a pragmatic decision after LangGraph
failed to build on Windows, and turned out to be simpler to reason about and debug.

---

## 11. Open-Source Compliance

All models, libraries, and datasets are Apache 2.0 / MIT / public. No proprietary
APIs are used at runtime. The full codebase is Apache 2.0 licensed.

### OSS Libraries Used

| Library | License | Link | Role |
|---------|---------|------|------|
| PyTorch | BSD-3-Clause | https://pytorch.org | Tensor computation + CUDA |
| Transformers | Apache 2.0 | https://huggingface.co/docs/transformers | Model loading, 4-bit inference |
| PEFT | Apache 2.0 | https://github.com/huggingface/peft | LoRA fine-tuning |
| sentence-transformers | Apache 2.0 | https://www.sbert.net | BGE embeddings + cross-encoder |
| FAISS | MIT | https://github.com/facebookresearch/faiss | Vector similarity search |
| bitsandbytes | MIT | https://github.com/bitsandbytes-foundation/bitsandbytes | 4-bit NF4 quantization |
| PyMuPDF | AGPL | https://pymupdf.readthedocs.io | 3GPP PDF text extraction |
| pdfplumber | MIT | https://github.com/jsvine/pdfplumber | PDF table extraction |
| Gradio | Apache 2.0 | https://gradio.app | Chat UI |
| FastAPI | MIT | https://fastapi.tiangolo.com | REST API |
| Datasets | Apache 2.0 | https://huggingface.co/docs/datasets | TeleQnA data loading |
| PyYAML | MIT | https://pyyaml.org | Configuration |
| pyzipper | MIT | https://github.com/dsdt/pyzipper | AES-encrypted TeleQnA zip extraction |

### Open-Weight Models Used

| Model | License | Link |
|-------|---------|------|
| Llama-3.2-3B-Tele-it | Apache 2.0 | https://huggingface.co/AliMaatouk/Llama-3.2-3B-Tele-it |
| BGE-Large-en-v1.5 | MIT | https://huggingface.co/BAAI/bge-large-en-v1.5 |
| BGE-Reranker-v2-m3 | MIT | https://huggingface.co/BAAI/bge-reranker-v2-m3 |

### Models Published by This Project

| Model | License | Link |
|-------|---------|------|
| TeleQnA LoRA adapter | Apache 2.0 | https://huggingface.co/fried333/teleagent-rag-lora-adapter |
| NN Router | Apache 2.0 | https://huggingface.co/fried333/teleagent-rag-nn-router |

### Datasets Published by This Project

| Dataset | License | Link |
|---------|---------|------|
| O-RAN Alarm KB (24 patterns) | Apache 2.0 | https://huggingface.co/datasets/fried333/teleagent-rag-alarm-kb |

---

*Updated for Phase 2: NN Router filtering, intent-aware prompts, 4-bit local
inference, claim-level grounding verifier, adaptive retrieval gating, and real
TeleQnA MCQ accuracy + retrieval benchmarks.*
