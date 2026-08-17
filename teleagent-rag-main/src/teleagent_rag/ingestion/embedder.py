"""Embedding module using BGE-Large."""

import torch
import numpy as np
from typing import List
from sentence_transformers import SentenceTransformer


class Embedder:
    """BGE-Large embedding model wrapper."""

    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5", device: str = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        print(f"[*] Loading embedding model on {device.upper()}...")
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"[*] Embedding model loaded (dim={self.dim})")

    def embed(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Embed a list of texts."""
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 50,
            normalize_embeddings=True
        )
        return np.array(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query with BGE prefix."""
        prefixed = f"Represent this sentence for retrieval: {query}"
        return self.embed([prefixed])[0]
