"""Dataset downloader for TeleQnA and other telecom datasets."""

import os
import json
import urllib.request
from pathlib import Path

# pyzipper supports AES-encrypted zips (TeleQnA uses AES, not legacy ZipCrypto).
# Falls back to zipfile if pyzipper is not installed.
try:
    import pyzipper as zipfile_mod
    _HAS_PYZIPPER = True
except ImportError:
    import zipfile as zipfile_mod
    _HAS_PYZIPPER = False


TELEQNA_URL = "https://github.com/netop-team/TeleQnA/raw/main/TeleQnA.zip"
TELEQNA_PASSWORD = "teleqnadataset"


def download_teleqna(output_dir: str = "data/TeleQnA") -> str:
    """Download and extract TeleQnA dataset."""
    os.makedirs(output_dir, exist_ok=True)
    zip_path = os.path.join(output_dir, "TeleQnA.zip")

    if not os.path.exists(zip_path):
        print(f"[*] Downloading TeleQnA from {TELEQNA_URL}...")
        urllib.request.urlretrieve(TELEQNA_URL, zip_path)
        print(f"  Downloaded: {zip_path}")
    else:
        print(f"[*] TeleQnA already downloaded: {zip_path}")

    # Extract — TeleQnA uses AES encryption, requires pyzipper.
    extract_dir = os.path.join(output_dir, "extracted")
    if not os.path.exists(extract_dir):
        print(f"[*] Extracting... (using {'pyzipper' if _HAS_PYZIPPER else 'zipfile'})")
        try:
            with zipfile_mod.ZipFile(zip_path, 'r') as zf:
                zf.extractall(extract_dir, pwd=TELEQNA_PASSWORD.encode())
        except RuntimeError as e:
            if not _HAS_PYZIPPER:
                raise RuntimeError(
                    "TeleQnA zip uses AES encryption. Install pyzipper: "
                    "pip install pyzipper"
                ) from e
            raise
        print(f"  Extracted to: {extract_dir}")

    return extract_dir


def load_teleqna(data_dir: str = "data/TeleQnA/extracted") -> dict:
    """Load TeleQnA questions."""
    json_files = list(Path(data_dir).glob("**/*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {data_dir}")

    with open(json_files[0], 'r', encoding='utf-8') as f:
        data = json.load(f)

    return data


def download_all(config_path: str = "configs/default.yaml"):
    """Download all required datasets."""
    import yaml
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print("="*60)
    print("  TeleAgent-RAG — Dataset Downloader")
    print("="*60)

    teleqna_dir = download_teleqna(config['paths']['data_dir'] + "/TeleQnA")
    print(f"\n[*] TeleQnA ready at: {teleqna_dir}")

    data = load_teleqna(teleqna_dir)
    print(f"[*] Loaded {len(data)} questions")
    print(f"[*] Sample categories: {set(v.get('category', 'unknown') for v in data.values() if isinstance(v, dict))}")

    print(f"\n{'='*60}")
    print("  Download complete")
    print(f"{'='*60}")
