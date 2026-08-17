import json

def code(*lines):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": [l if l.endswith("\n") else l + "\n" for l in lines]}

def md(*lines):
    return {"cell_type": "markdown", "metadata": {},
            "source": [l if l.endswith("\n") else l + "\n" for l in lines]}

cells = []

cells.append(md(
    "# TeleAgent-RAG — LoRA Fine-Tuning on TeleQnA (Colab)",
    "",
    "Fine-tunes **Llama-3.2-3B-Tele-it** with QLoRA so it answers TeleQnA multiple-choice",
    "questions better. Runs on a **free T4 GPU** (~1–2 h for 8k examples).",
    "",
    "**Self-contained** — it downloads the public TeleQnA dataset itself, so you do **not**",
    "need to clone the private repo.",
    "",
    "### Before you start",
    "`Runtime` → `Change runtime type` → **T4 GPU** → Save. Then run cells top to bottom.",
))

cells.append(md("## 1. Check the GPU (should say Tesla T4)"))
cells.append(code("!nvidia-smi"))

cells.append(md("## 2. Install dependencies (~1–2 min)"))
cells.append(code(
    '!pip install -q "transformers>=4.44" "peft>=0.11" "datasets>=2.20" \\',
    '    "accelerate>=0.33" "bitsandbytes>=0.43" pyzipper',
))

cells.append(md(
    "## 3. Download + decrypt the TeleQnA dataset (public)",
    "",
    "The official TeleQnA zip is AES-encrypted with the public password `teleqnadataset`.",
))
cells.append(code(
    "import urllib.request, pyzipper, json",
    "",
    "URL = 'https://raw.githubusercontent.com/netop-team/TeleQnA/main/TeleQnA.zip'",
    "urllib.request.urlretrieve(URL, 'TeleQnA.zip')",
    "with pyzipper.AESZipFile('TeleQnA.zip') as z:",
    "    z.setpassword(b'teleqnadataset')",
    "    DATA = json.loads(z.read('TeleQnA.txt').decode('utf-8'))",
    "print('Loaded', len(DATA), 'questions')",
    "print(list(DATA.values())[0])",
))

cells.append(md(
    "## 4. Train the LoRA adapter",
    "",
    "4-bit QLoRA, rank 16 on the attention projections. The first 500 shuffled questions",
    "are held out (matches the benchmark seed) so training never sees them. Lower `N` for a",
    "quicker first run (e.g. `N = 3000`).",
))
cells.append(code(
    "import re, random, torch",
    "from datasets import Dataset",
    "from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,",
    "                          TrainingArguments, Trainer, DataCollatorForLanguageModeling)",
    "from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training",
    "",
    "MODEL = 'AliMaatouk/Llama-3.2-3B-Tele-it'",
    "N = 8000",
    "EPOCHS = 1",
    "MAX_LEN = 1024",
    "OUT = 'lora_adapter'",
    "GOLD = re.compile(r'option\\s*(\\d+)', re.IGNORECASE)",
    "",
    "items = []",
    "for q in DATA.values():",
    "    if 'question' not in q or 'answer' not in q: continue",
    "    opts = [q[k] for k in sorted(q) if re.fullmatch(r'option \\d+', k)]",
    "    m = GOLD.search(q['answer'])",
    "    if not opts or not m: continue",
    "    g = int(m.group(1))",
    "    if not (1 <= g <= len(opts)): continue",
    "    items.append({'question': q['question'], 'options': opts, 'gold': g,",
    "                  'explanation': q.get('explanation', '')})",
    "random.seed(42); random.shuffle(items)",
    "items = items[500:500 + N]",
    "print('Training examples:', len(items))",
    "",
    "tok = AutoTokenizer.from_pretrained(MODEL)",
    "if tok.pad_token is None: tok.pad_token = tok.eos_token",
    "",
    "SYSTEM = ('You are a telecom expert answering a multiple-choice question. "
    "Reply with the correct option number, then a short justification.')",
    "",
    "# The Tele tokenizer has no chat_template, so build the Llama-3 prompt explicitly.",
    "def build_prompt(system, user, assistant=None):",
    "    t = (f'<|begin_of_text|><|start_header_id|>system<|end_header_id|>\\n\\n{system}<|eot_id|>'",
    "         f'<|start_header_id|>user<|end_header_id|>\\n\\n{user}<|eot_id|>')",
    "    if assistant is None:",
    "        return t + '<|start_header_id|>assistant<|end_header_id|>\\n\\n'",
    "    return t + f'<|start_header_id|>assistant<|end_header_id|>\\n\\n{assistant}<|eot_id|>'",
    "",
    "def to_text(ex):",
    "    opts = '\\n'.join(f'{i+1}. {o}' for i, o in enumerate(ex['options']))",
    "    expl = (' ' + ex['explanation'].strip()) if ex['explanation'] else ''",
    "    user = f\"Question: {ex['question']}\\n\\nOptions:\\n{opts}\"",
    "    assistant = f\"Option {ex['gold']}: {ex['options'][ex['gold']-1]}.{expl}\"",
    "    return build_prompt(SYSTEM, user, assistant)",
    "",
    "texts = [to_text(e) for e in items]",
    "ds = Dataset.from_dict({'text': texts}).map(",
    "    lambda b: tok(b['text'], truncation=True, max_length=MAX_LEN, add_special_tokens=False),",
    "    batched=True, remove_columns=['text'])",
    "",
    "bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',",
    "                         bnb_4bit_compute_dtype=torch.float16,",
    "                         bnb_4bit_use_double_quant=True)",
    "model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,",
    "                                             device_map='auto')",
    "model = prepare_model_for_kbit_training(model)",
    "model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,",
    "        bias='none', task_type='CAUSAL_LM',",
    "        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']))",
    "model.print_trainable_parameters()",
    "",
    "args = TrainingArguments(output_dir='ckpt', per_device_train_batch_size=2,",
    "        gradient_accumulation_steps=8, num_train_epochs=EPOCHS, learning_rate=2e-4,",
    "        fp16=True, logging_steps=20, save_strategy='no', report_to='none',",
    "        warmup_ratio=0.03, lr_scheduler_type='cosine')",
    "Trainer(model=model, args=args, train_dataset=ds,",
    "        data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()",
    "",
    "model.save_pretrained(OUT); tok.save_pretrained(OUT)",
    "print('Saved adapter to', OUT)",
))

cells.append(md(
    "## 5. (Optional) Quick sanity check on a 150-question holdout",
    "",
    "Closed-book MCQ accuracy of the fine-tuned model (no retrieval here). Compare to the",
    "~50% base baseline. A few points up means the adapter learned something useful.",
))
cells.append(code(
    "allq = []",
    "for q in DATA.values():",
    "    if 'question' not in q or 'answer' not in q: continue",
    "    opts = [q[k] for k in sorted(q) if re.fullmatch(r'option \\d+', k)]",
    "    m = GOLD.search(q['answer'])",
    "    if not opts or not m: continue",
    "    g = int(m.group(1))",
    "    if not (1 <= g <= len(opts)): continue",
    "    allq.append({'question': q['question'], 'options': opts, 'gold': g})",
    "random.seed(42); random.shuffle(allq)",
    "holdout = allq[:150]   # within the reserved first-500, never trained on",
    "",
    "def predict(ex):",
    "    opts = '\\n'.join(f'{i+1}. {o}' for i, o in enumerate(ex['options']))",
    "    sysmsg = 'You are a telecom expert answering a multiple-choice question. "
    "Reply with ONLY the option number.'",
    "    user = f\"Question: {ex['question']}\\n\\nOptions:\\n{opts}\\n\\nAnswer (number only):\"",
    "    prompt = build_prompt(sysmsg, user)",
    "    enc = tok(prompt, return_tensors='pt', add_special_tokens=False).to(model.device)",
    "    out = model.generate(**enc, max_new_tokens=8, do_sample=False,",
    "                         pad_token_id=tok.pad_token_id)",
    "    txt = tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)",
    "    mm = re.search(r'\\d+', txt)",
    "    return int(mm.group()) if mm else 1",
    "",
    "correct = sum(1 for ex in holdout if predict(ex) == ex['gold'])",
    "print(f'Fine-tuned closed-book accuracy: {correct}/{len(holdout)} = "
    "{correct/len(holdout):.1%}')",
))

cells.append(md("## 6. Download the adapter to your laptop"))
cells.append(code(
    "from google.colab import files",
    "!zip -r lora_adapter.zip lora_adapter",
    "files.download('lora_adapter.zip')",
))

cells.append(md(
    "## 7. Use it locally",
    "",
    "1. Unzip into `data/models/lora_adapter/` (so it has `adapter_config.json`,",
    "   `adapter_model.safetensors`, tokenizer files).",
    "2. In `configs/default.yaml` set:",
    "   ```yaml",
    "   models:",
    "     lightweight:",
    "       adapter_path: \"data/models/lora_adapter\"",
    "   ```",
    "3. `pip install peft`, then run as usual:",
    "   ```bash",
    "   python -m src.teleagent_rag.cli --mcq --n 150 --baseline",
    "   ```",
    "   Compare the new `accuracy_rag` against `data/results/mcq_kb_expanded.json`.",
    "",
    "---",
    "### (Only if you want the full private repo in Colab)",
    "Not needed for fine-tuning. To clone the private repo, use a GitHub Personal Access",
    "Token (Settings → Developer settings → Fine-grained tokens → repo read):",
    "```python",
    "TOKEN = 'github_pat_xxx'   # keep secret; do not commit",
    "!git clone https://{TOKEN}@github.com/THARUN-KUMAR-T/teleagent-rag.git",
    "```",
))

nb = {"cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}

with open("notebooks/TeleAgent_RAG_LoRA_Colab.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("wrote notebook with", len(cells), "cells")
