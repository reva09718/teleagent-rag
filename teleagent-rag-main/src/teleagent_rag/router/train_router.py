"""Train NN Router — auto-label TeleQnA queries, train MLP classifier."""

import os
import sys
import json
import yaml
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.teleagent_rag.router.nn_router import (
    NNRouter, train_router, save_router, load_router, auto_label_queries
)
from src.teleagent_rag.ingestion.embedder import Embedder


# Telecom queries covering all 4 categories
TRAINING_QUERIES = [
    # RRC (category 0)
    "What is RRC Reconfiguration?",
    "How does RRC connection establishment work?",
    "What happens when T304 expires?",
    "Explain RRC connection release procedure",
    "What is RRC_CONNECTED state?",
    "How does RRC_IDLE to RRC_CONNECTED transition work?",
    "What is conditional handover in NR?",
    "What triggers RRC re-establishment?",
    "How does T310 timer work in RRC?",
    "What is the purpose of RRCRelease message?",
    "Explain DAPS handover in 5G NR",
    "What is RRC_INACTIVE state?",
    "How does SCell addition work via RRC?",
    "What information does RRCReconfiguration contain?",
    "When is RRCReconfigurationReject sent?",
    "What is the purpose of T300 timer?",
    "How does RRC connection resume work?",
    "What is conditional PSCell change?",
    "Explain mobility from NR to E-UTRA",
    "What is the RRC reconfiguration for SPS?",

    # O-RAN (category 1)
    "What are O-RAN alarm codes?",
    "How to read PM counters in O-RAN?",
    "What is the O-RAN architecture?",
    "Explain O-RAN near-RT RIC",
    "What are O-RAN KPIs for network performance?",
    "How does O-RAN xApps work?",
    "What is the O-RAN fronthaul interface?",
    "Explain O-RAN WG specifications",
    "What are O-RAN performance metrics?",
    "How to detect anomalies in O-RAN logs?",
    "What is the O-RAN non-RT RIC?",
    "Explain O-RAN E2 interface",
    "What is O-RAN SMO?",
    "How does O-RAN A1 interface work?",
    "What are O-RAN alarm correlations?",

    # Optimization (category 2)
    "How to optimize handover parameters?",
    "What is the best RACH configuration?",
    "How to improve throughput in 5G NR?",
    "What parameters affect network capacity?",
    "How to reduce handover failure rate?",
    "What is load balancing in RAN?",
    "How to optimize PRACH configuration?",
    "What is the optimal SSB periodicity?",
    "How to tune T304 timer for handover?",
    "What is mobility optimization in NR?",
    "How to optimize PUSCH power control?",
    "What is coverage optimization in 5G?",
    "How to improve RACH success rate?",
    "What parameters control beam management?",
    "How to optimize DRX parameters?",

    # General (category 3)
    "What is 5G NR?",
    "Explain the difference between NSA and SA",
    "What is EN-DC?",
    "What is a gNodeB?",
    "Explain the 3GPP release schedule",
    "What is massive MIMO?",
    "What is network slicing?",
    "Explain 5G QoS framework",
    "What is the PDCP layer?",
    "What is the RLC layer?",
    "Explain MAC layer in 5G NR",
    "What is beamforming?",
    "What is carrier aggregation?",
    "Explain the 5G core network architecture",
    "What is service-based architecture?",
]


def train_and_save():
    """Train NN Router and save to disk."""
    config_path = "configs/default.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    categories = config['router']['categories']
    input_dim = config['router']['input_dim']
    hidden_dim = config['router']['hidden_dim']
    num_categories = config['router']['num_categories']

    print("="*60)
    print("  TeleAgent-RAG — NN Router Training")
    print("="*60)
    print(f"  Categories: {categories}")
    print(f"  Training queries: {len(TRAINING_QUERIES)}")
    print(f"  Model: MLP ({input_dim} -> {hidden_dim} -> {num_categories})")
    print("="*60 + "\n")

    # Step 1: Embed all training queries
    print("[1/4] Loading embedding model...")
    embedder = Embedder(config['models']['embedding']['name'])

    print("[2/4] Auto-labeling queries...")
    embeddings, labels = auto_label_queries(TRAINING_QUERIES, embedder, categories)

    # Show label distribution
    unique, counts = np.unique(labels, return_counts=True)
    for cat_idx, count in zip(unique, counts):
        cat_name = categories[cat_idx] if cat_idx < len(categories) else "unknown"
        print(f"  {cat_name}: {count} queries")
    print(f"  Total: {len(labels)} queries\n")

    # Step 2: Train the router
    print("[3/4] Training NN Router...")
    model = NNRouter(input_dim=input_dim, hidden_dim=hidden_dim,
                     num_categories=num_categories)
    train_router(model, embeddings, labels, epochs=100, lr=0.001)

    # Step 3: Save
    print("\n[4/4] Saving trained router...")
    os.makedirs("data/models", exist_ok=True)
    save_path = "data/models/nn_router.pt"
    save_router(model, save_path)

    # Verify by predicting on a few test queries
    print("\n[*] Verification — test predictions:")
    test_queries = [
        "What is RRC handover?",
        "How to read O-RAN alarms?",
        "Optimize PRACH parameters",
        "What is 5G network slicing?",
    ]
    for q in test_queries:
        emb = embedder.embed_query(q)
        pred = model.predict(emb)
        probs = model.predict_proba(emb)
        cat = categories[pred]
        conf = probs[pred]
        print(f"  '{q[:40]}...' -> {cat} ({conf:.1%})")

    print(f"\n{'='*60}")
    print(f"  NN Router trained and saved to {save_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    train_and_save()
