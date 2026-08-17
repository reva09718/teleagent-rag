"""Upload LoRA adapter and NN Router to HuggingFace.

Usage:
    # First login: huggingface-cli login
    # Then run:
    python upload_to_hf.py --username YOUR_HF_USERNAME
"""

import os
import argparse
from huggingface_hub import HfApi, create_repo


def upload_lora(api, username):
    """Upload LoRA adapter as a model repo."""
    repo_id = f"{username}/teleagent-rag-lora-adapter"
    print(f"\n[*] Creating model repo: {repo_id}")
    create_repo(repo_id, repo_type="model", exist_ok=True)

    print(f"[*] Uploading LoRA adapter files...")
    api.upload_folder(
        folder_path="data/models/lora_adapter",
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"[*] LoRA adapter uploaded: https://huggingface.co/{repo_id}")
    return repo_id


def upload_nn_router(api, username):
    """Upload NN Router as a model repo."""
    repo_id = f"{username}/teleagent-rag-nn-router"
    print(f"\n[*] Creating model repo: {repo_id}")
    create_repo(repo_id, repo_type="model", exist_ok=True)

    print(f"[*] Uploading NN Router...")
    api.upload_file(
        path_or_fileobj="data/models/nn_router.pt",
        path_in_repo="nn_router.pt",
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"[*] NN Router uploaded: https://huggingface.co/{repo_id}")
    return repo_id


def upload_alarm_kb(api, username):
    """Upload alarm KB + SpotLight info as a dataset repo."""
    repo_id = f"{username}/teleagent-rag-alarm-kb"
    print(f"\n[*] Creating dataset repo: {repo_id}")
    create_repo(repo_id, repo_type="dataset", exist_ok=True)

    print(f"[*] Uploading alarm KB...")
    api.upload_file(
        path_or_fileobj="data/oran_alarms/alarm_kb.json",
        path_in_repo="alarm_kb.json",
        repo_id=repo_id,
        repo_type="dataset",
    )
    print(f"[*] Alarm KB uploaded: https://huggingface.co/datasets/{repo_id}")
    return repo_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--username", required=True,
                    help="Your HuggingFace username (e.g. THARUN-KUMAR-T)")
    args = ap.parse_args()

    api = HfApi()

    print("=" * 60)
    print("  TeleAgent-RAG — HuggingFace Upload")
    print(f"  Username: {args.username}")
    print("=" * 60)

    lora_repo = upload_lora(api, args.username)
    router_repo = upload_nn_router(api, args.username)
    alarm_repo = upload_alarm_kb(api, args.username)

    print(f"\n{'=' * 60}")
    print("  Upload complete! Add these links to README.md:")
    print(f"{'=' * 60}")
    print(f"  LoRA adapter:  https://huggingface.co/{lora_repo}")
    print(f"  NN Router:     https://huggingface.co/{router_repo}")
    print(f"  Alarm KB:      https://huggingface.co/datasets/{alarm_repo}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
