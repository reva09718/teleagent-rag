"""TeleAgent-RAG Model Loader — Download and test inference with Tele-LLMs.

Usage:
    python model_loader.py              # Test with lightweight 3B model
    python model_loader.py --model 8B   # Test with 8B model
"""

import os
import argparse
import torch
from pathlib import Path

MODELS = {
    "3B": {
        "name": "AliMaatouk/Llama-3.2-3B-Tele-it",
        "desc": "Lightweight telecom-specialized LLM (3B params, CPU-friendly)"
    },
    "8B": {
        "name": "AliMaatouk/LLama-3-8B-Tele-it",
        "desc": "Full telecom-specialized LLM (8B params, GPU recommended)"
    },
    "2B": {
        "name": "AliMaatouk/Gemma-2-2B-Tele",
        "desc": "Verification agent model (2B params)"
    },
}


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model(model_id: str):
    """Load model and tokenizer from HuggingFace with CPU/GPU auto-detection."""
    from transformers import AutoTokenizer, AutoModelForCausalLM

    device = get_device()
    print(f"[*] Device: {device.upper()}")
    print(f"[*] Loading: {model_id}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        ).to("cuda")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )

    return model, tokenizer


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 200) -> str:
    """Run inference on a telecom query."""
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0, len(inputs["input_ids"][0]):]
    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description="TeleAgent-RAG Model Loader")
    parser.add_argument(
        "--model", choices=["3B", "2B", "8B"], default="3B",
        help="Which Tele-LLM variant to load"
    )
    args = parser.parse_args()

    config = MODELS[args.model]
    print(f"\n{'='*60}")
    print(f"  TeleAgent-RAG — Step 2: Model Loader")
    print(f"  Model: {config['name']}")
    print(f"  {config['desc']}")
    print(f"{'='*60}\n")

    model, tokenizer = load_model(config["name"])

    test_queries = [
        "Explain to me what EN-DC means in 5G telecommunications.",
        "What is the purpose of RRC reconfiguration in 3GPP NR?",
    ]

    for query in test_queries:
        print(f"\n{'-'*60}")
        print(f"[Q] {query}")
        from .prompt_format import build_prompt
        prompt = build_prompt(
            "You are a telecom expert assistant. Answer concisely.",
            query,
        )
        response = generate(model, tokenizer, prompt)
        print(f"[A] {response[:300]}")
        if len(response) > 300:
            print(f"    ... (truncated, total {len(response)} chars)")

    print(f"\n{'='*60}")
    print("  Step 2 complete -- model inference working")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
