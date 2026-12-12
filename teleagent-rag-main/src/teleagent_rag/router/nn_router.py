"""NN Router — lightweight MLP for query-to-document-category routing."""

import os
import json
import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple


class NNRouter(nn.Module):
    """Lightweight MLP that routes queries to document categories."""

    def __init__(self, input_dim: int = 1024, hidden_dim: int = 256,
                 num_categories: int = 4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_categories)
        )

    def forward(self, x):
        return self.fc(x)

    def predict(self, embedding: np.ndarray) -> int:
        """Predict category index for a single embedding."""
        self.eval()
        with torch.no_grad():
            x = torch.tensor(embedding, dtype=torch.float32).unsqueeze(0)
            logits = self.fc(x)
            return int(torch.argmax(logits, dim=1).item())

    def predict_proba(self, embedding: np.ndarray) -> np.ndarray:
        """Predict category probabilities."""
        self.eval()
        with torch.no_grad():
            x = torch.tensor(embedding, dtype=torch.float32).unsqueeze(0)
            logits = self.fc(x)
            probs = torch.softmax(logits, dim=1)
            return probs.numpy()[0]


def train_router(model: NNRouter, embeddings: np.ndarray, labels: np.ndarray,
                 epochs: int = 50, lr: float = 0.001) -> dict:
    """Train the NN Router on labeled query embeddings."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    X = torch.tensor(embeddings, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)

    losses = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if (epoch + 1) % 10 == 0:
            acc = (torch.argmax(outputs, dim=1) == y).float().mean().item()
            print(f"  Epoch {epoch+1}/{epochs} — Loss: {loss.item():.4f} — Acc: {acc:.2%}")

    return {'losses': losses, 'final_loss': losses[-1]}


def save_router(model: NNRouter, path: str):
    """Save trained router model."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"[*] Router saved to {path}")


def load_router(model: NNRouter, path: str) -> NNRouter:
    """Load trained router model."""
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    print(f"[*] Router loaded from {path}")
    return model


def auto_label_queries(queries: List[str], embedder, categories: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Auto-label queries using keyword matching (bootstrap for training)."""
    category_keywords = {
        'rrc': ['rrc', 'reconfiguration', 'handover', 'connection', 'release', 't304', 't310', 'idle', 'connected'],
        'oran': ['oran', 'alarm', 'log', 'pm', 'counter', 'kpi', 'metric', 'performance'],
        'optimization': ['optimize', 'improvement', 'parameter', 'tuning', 'threshold', 'capacity', 'throughput'],
        'general': ['what is', 'explain', 'define', 'describe', 'overview', 'introduction']
    }

    embeddings = embedder.embed(queries)
    labels = []

    for query in queries:
        query_lower = query.lower()
        best_cat = 3  # default to 'general'
        best_score = 0

        for cat_idx, cat_name in enumerate(categories[:3]):
            keywords = category_keywords.get(cat_name, [])
            score = sum(1 for kw in keywords if kw in query_lower)
            if score > best_score:
                best_score = score
                best_cat = cat_idx

        labels.append(best_cat)

    return embeddings, np.array(labels)
