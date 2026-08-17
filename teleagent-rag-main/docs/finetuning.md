# Fine-tuning the Generation LLM (LoRA on TeleQnA)

Two fine-tuning approaches are provided:

1. **Closed-book LoRA** (`training/lora_finetune.py`) — trains on
   (question + options -> answer). Simpler, faster, but the model doesn't
   learn to use retrieved context.

2. **RAG-aware LoRA** (`training/lora_finetune_rag.py`) — trains on
   (context + question + options -> answer). The model learns to READ and
   USE retrieved 3GPP context, flipping RAG from hurting accuracy to
   helping accuracy. **Recommended.**

Both run on a **free Google Colab T4 GPU** (16 GB).

---

## A. RAG-aware LoRA (Recommended)

### Step 1: Open Colab
1. Open <https://colab.research.google.com> → **New notebook**.
2. **Runtime → Change runtime type → T4 GPU**.

### Step 2: Clone and install (one cell)
```python
!git clone https://github.com/THARUN-KUMAR-T/teleagent-rag.git
%cd teleagent-rag
!pip install -q "transformers>=4.44" "peft>=0.11" "datasets>=2.20" \
    "accelerate>=0.33" "bitsandbytes>=0.43" faiss-cpu sentence-transformers pyyaml
```

### Step 3: Run RAG-aware training (one cell)
```python
!python training/lora_finetune_rag.py --n 8000 --epochs 2
```

This script does everything on Colab:
- Loads TeleQnA questions from the repo
- Retrieves 3GPP context for each question (BGE + FAISS, CPU)
- Fine-tunes the LoRA adapter WITH context (4-bit QLoRA, T4 GPU)
- ~3-4 hours total on free T4

Watch the loss in the logs. The script caches retrieved context to
`data/TeleQnA/rag_training_data.json` so reruns skip the retrieval step.

### Step 4: Download the adapter
```python
from google.colab import files
!cd training/outputs && zip -r lora_adapter_rag.zip lora_adapter_rag
files.download("training/outputs/lora_adapter_rag.zip")
```

### Step 5: Use locally
1. Unzip into `data/models/lora_adapter/` (replaces old adapter).
2. Run benchmark:
```bash
python -m src.teleagent_rag.cli --mcq --n 150 --baseline
```

---

## B. Closed-book LoRA (Original)

### Step 1-2: Same as above

### Step 3: Run closed-book training
```python
!python training/lora_finetune.py --n 8000 --epochs 2
```

~1-2 hours on T4. Improved MCQ accuracy from 55.3% to 66.0% (closed-book),
but RAG context still hurts accuracy because the model wasn't trained to
use it.

---

## C. Why RAG-aware is better

| Approach | Training Input | MCQ RAG Accuracy | RAG vs Baseline |
|---|---|---|---|
| No LoRA | — | 55.3% | -2% (RAG hurts) |
| Closed-book LoRA | question → answer | 66.0% | -2% (RAG still hurts) |
| **RAG-aware LoRA** | **context + question → answer** | **Target: 70%+** | **Target: +5% (RAG helps)** |

The RAG-aware adapter teaches the model to:
- Read 3GPP context chunks when they're relevant
- Ignore context when the question is out-of-domain
- Cite specific sections in its justifications

---

## Notes & knobs

- **Memory:** QLoRA 4-bit on a 3B model uses ~8-10 GB during training — fits a T4.
  `gradient_checkpointing=True` is enabled to save memory.
  If you hit OOM, reduce `--max_len` from 1536 to 1024.
- **Multiple free sessions:** Colab T4 sessions are time-limited. `--n 3000
  --epochs 1` finishes faster; the context cache speeds up reruns.
- **Batch size:** `per_device_train_batch_size=1` with
  `gradient_accumulation_steps=16` gives effective batch size 16.
- **Don't overfit:** 2 epochs works well. More than 3 epochs can hurt.
