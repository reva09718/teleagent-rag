"""Generation Agent — generate answers using Tele-LLMs with retrieved context.

Loads Llama-3.2-3B-Tele-it in 4-bit (NF4) so it fits comfortably on a 6 GB GPU
(~2.3 GB of weights) and leaves room for the embedding model. Uses the model's
native chat template instead of hand-rolled role tags.
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from ..prompt_format import build_prompt


class GenerationAgent:
    """Generates answers using a telecom-specialized LLM with retrieved context."""

    def __init__(self, model_name: str = "AliMaatouk/Llama-3.2-3B-Tele-it",
                 device: str = None, load_in_4bit: bool = True,
                 adapter_path: str = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model_name = model_name

        print(f"[*] Loading generation model '{model_name}' on {device.upper()}"
              f"{' (4-bit NF4)' if load_in_4bit and device == 'cuda' else ''}...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs = {"trust_remote_code": True}
        if load_in_4bit and device == "cuda":
            # NF4 4-bit quantization: ~2.3 GB instead of ~6.5 GB fp16.
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["device_map"] = {"": 0}
        else:
            model_kwargs["torch_dtype"] = torch.float16 if device == "cuda" else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        if not (load_in_4bit and device == "cuda"):
            self.model = self.model.to(device)

        # Optionally attach a LoRA adapter fine-tuned on TeleQnA (see
        # training/lora_finetune.py and docs/finetuning.md).
        if adapter_path and os.path.isdir(adapter_path):
            try:
                from peft import PeftModel
                self.model = PeftModel.from_pretrained(self.model, adapter_path)
                print(f"[*] LoRA adapter loaded from {adapter_path}")
            except Exception as e:
                print(f"[!] Failed to load LoRA adapter ({e}); using base model")

        self.model.eval()

        # Llama-3 end-of-turn token used to stop generation cleanly.
        self._eot_ids = [self.tokenizer.eos_token_id]
        eot = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if isinstance(eot, int) and eot >= 0:
            self._eot_ids.append(eot)

        print("[*] Generation model loaded")

    SYSTEM_PROMPT = (
        "You are a telecom RAN expert assistant. Answer the user's question using "
        "the provided 3GPP context where relevant. Cite sources as [Source N]. "
        "If the context does not contain the answer, rely on your telecom knowledge "
        "and clearly state that the answer is from general knowledge, not the specs. "
        "Be concise, technical, and accurate."
    )

    # Intent-specific system prompts for structured, high-quality answers.
    _INTENT_PROMPTS = {
        "root_cause_analysis": (
            "You are a telecom RAN expert performing root cause analysis. "
            "Using the provided 3GPP context where relevant, structure your answer as: "
            "1) Most likely cause, 2) Contributing factors, 3) Recommended diagnostic steps. "
            "Cite sources as [Source N]. Be specific about timers, messages, and procedures."
        ),
        "configuration_guidance": (
            "You are a telecom RAN expert providing configuration guidance. "
            "Using the provided 3GPP context, give step-by-step instructions with specific "
            "parameter names, valid ranges, and default values. Cite sources as [Source N]. "
            "If a parameter is not in the context, state its typical value from experience."
        ),
        "comparison": (
            "You are a telecom RAN expert comparing technologies or procedures. "
            "Using the provided 3GPP context, present differences in a structured format "
            "with clear criteria. Cite sources as [Source N]."
        ),
        "knowledge_lookup": (
            "You are a telecom RAN expert answering a knowledge question. "
            "Using the provided 3GPP context, define or explain the concept clearly "
            "with technical precision. Cite sources as [Source N]."
        ),
        "conditional_query": (
            "You are a telecom RAN expert explaining when a condition or trigger applies. "
            "Using the provided 3GPP context, list the specific conditions, triggers, "
            "and scenarios. Cite sources as [Source N]."
        ),
    }

    def _system_prompt_for(self, intent: str = None) -> str:
        """Return the system prompt tailored to the query intent."""
        if intent and intent in self._INTENT_PROMPTS:
            return self._INTENT_PROMPTS[intent]
        return self.SYSTEM_PROMPT

    PROMPT_CHUNKS = 4

    def _build_context(self, context_chunks: list, max_chunks: int = PROMPT_CHUNKS,
                       char_budget: int = 600) -> str:
        parts = []
        for i, chunk in enumerate(context_chunks[:max_chunks]):
            sec = chunk.get("section_id", "")
            doc = chunk.get("doc", "")
            tag = f"{doc} {sec}".strip()
            header = f"[Source {i+1}]" + (f" ({tag})" if tag else "")
            parts.append(f"{header}\n{chunk['text'][:char_budget].strip()}")
        return "\n\n".join(parts)

    def generate(self, query: str, context_chunks: list,
                 max_new_tokens: int = 256, intent: str = "general", *,
                 conversation_context: str = "", verification_feedback: str = "") -> str:
        """Generate an answer from the question and the retrieved evidence."""
        context = self._build_context(context_chunks)
        user_msg = (
            f"Context from 3GPP specifications:\n{context}\n\n"
            f"Question: {query}"
        )
        if conversation_context:
            user_msg += f"\n\nEarlier conversation:\n{conversation_context}"
        if verification_feedback:
            user_msg += f"\n\nVerification feedback:\n{verification_feedback}"
        return self.complete(self._system_prompt_for(intent), user_msg,
                             max_new_tokens, repetition_penalty=1.2)

    def plan_follow_up(self, question: str, chunks: list) -> str:
        """Ask the loaded answer model whether one missing fact warrants a search."""
        system = (
            "You plan searches of 3GPP specifications. Find one part of the user question "
            "that the excerpts leave unanswered. Write only a few search keywords for that "
            'part in double quotes, or "null" if another search would add little. '
            "Use timer names, message names, and clause numbers only when they are in the "
            "question or excerpts. Do not quote an excerpt or write an answer."
        )
        passages = self._build_context(chunks, max_chunks=3, char_budget=400)
        user = (f"Retrieved excerpts:\n{passages}\n\nOriginal question: {question}\n\n"
                "Search keywords for the unanswered part (or null):")
        return self.complete(system, user, max_new_tokens=40,
                             assistant_prefix='"', stop_at='"')

    def complete(self, system: str, user: str, max_new_tokens: int,
                 *, repetition_penalty: float = 1.0, assistant_prefix: str = "",
                 stop_at: str = "") -> str:
        """Run a bounded deterministic completion with the shared Tele-Llama."""
        prompt = build_prompt(system, user) + assistant_prefix
        enc = self.tokenizer(prompt, return_tensors="pt",
                             add_special_tokens=False).to(self.model.device)
        input_len = enc["input_ids"].shape[1]
        gen_inputs = dict(enc)
        if stop_at:
            gen_inputs.update(stop_strings=[stop_at], tokenizer=self.tokenizer)

        with torch.no_grad():
            outputs = self.model.generate(
                **gen_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self._eot_ids,
            )

        generated = outputs[0, input_len:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        for marker in ["\nassistant", "assistant<|", "<|start_header_id|>",
                       "CLIIIK", "\x00"]:
            idx = text.find(marker)
            if idx > 0:
                text = text[:idx].strip()
        return assistant_prefix + text

    def answer_mcq(self, question: str, options: list,
                   context_chunks: list = None) -> int:
        """Answer a multiple-choice question; return the 1-based option index.

        If context_chunks is given, the model answers open-book (RAG); otherwise
        it answers closed-book (parametric knowledge only) — useful as a baseline.
        """
        opts = "\n".join(f"{i+1}. {opt}" for i, opt in enumerate(options))
        if context_chunks:
            context = self._build_context(context_chunks, max_chunks=4, char_budget=500)
            user_msg = (
                f"Context from 3GPP specifications:\n{context}\n\n"
                f"Question: {question}\n\nOptions:\n{opts}"
            )
            system = ("You are a telecom expert answering a multiple-choice question. "
                      "Reference material is provided; use it only if it is relevant "
                      "to the question, otherwise rely on your own knowledge. "
                      "Reply with ONLY the option number of the best answer.")
        else:
            user_msg = f"Question: {question}\n\nOptions:\n{opts}"
            system = ("You are a telecom expert answering a multiple-choice question. "
                      "Reply with ONLY the option number of the best answer.")

        prompt = build_prompt(system, user_msg + "\n\nAnswer (number only):")
        enc = self.tokenizer(prompt, return_tensors="pt",
                             add_special_tokens=False).to(self.model.device)
        input_len = enc["input_ids"].shape[1]
        gen_inputs = dict(enc)

        with torch.no_grad():
            outputs = self.model.generate(
                **gen_inputs, max_new_tokens=8, do_sample=False,
                temperature=None, top_p=None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self._eot_ids,
            )
        text = self.tokenizer.decode(outputs[0, input_len:], skip_special_tokens=True)

        import re
        m = re.search(r"\d+", text)
        if m:
            choice = int(m.group())
            if 1 <= choice <= len(options):
                return choice
        return 1  # default fallback
