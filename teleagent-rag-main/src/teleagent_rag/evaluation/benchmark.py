"""Evaluation pipeline — RAGAS metrics + TeleQnA benchmark."""

import os
import json
import yaml
import time
import numpy as np
from typing import Dict, List
from pathlib import Path


def compute_retrieval_metrics(retrieved_chunks: List[Dict], relevant_doc: str) -> Dict:
    """Compute retrieval quality metrics."""
    retrieved_docs = [c.get('doc', '') for c in retrieved_chunks]

    # Recall: is the relevant doc in top-k?
    recall = 1.0 if relevant_doc in retrieved_docs else 0.0

    # MRR: reciprocal rank of first relevant result
    mrr = 0.0
    for i, doc in enumerate(retrieved_docs):
        if doc == relevant_doc:
            mrr = 1.0 / (i + 1)
            break

    # Top-k accuracy
    top_k_acc = 1.0 if relevant_doc in retrieved_docs else 0.0

    return {
        'recall': recall,
        'mrr': mrr,
        'top_k_accuracy': top_k_acc
    }


def compute_faithfulness(answer: str, context_chunks: List[Dict]) -> float:
    """Simple faithfulness check — percentage of answer sentences supported by context."""
    context_text = ' '.join([c['text'] for c in context_chunks])
    sentences = [s.strip() for s in answer.split('.') if len(s.strip()) > 10]

    if not sentences:
        return 0.0

    supported = 0
    for sent in sentences:
        # Check if key terms from the sentence appear in context
        words = sent.lower().split()
        key_words = [w for w in words if len(w) > 4]
        if key_words:
            matches = sum(1 for w in key_words if w in context_text.lower())
            if matches / len(key_words) > 0.3:
                supported += 1

    return supported / len(sentences) if sentences else 0.0


def run_benchmark(config_path: str = "configs/default.yaml"):
    """Run evaluation benchmark on TeleQnA or custom test set."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print("\n" + "="*60)
    print("  TeleAgent-RAG — Evaluation Benchmark")
    print("="*60 + "\n")

    # Import here to avoid circular imports
    from ..orchestrator import TeleAgentRAG
    from ..ingestion.data_downloader import load_teleqna

    # Load TeleQnA
    try:
        teleqna = load_teleqna(config['paths']['data_dir'] + "/TeleQnA/extracted")
        questions = list(teleqna.values())[:50]  # Sample 50 questions
    except FileNotFoundError:
        print("[!] TeleQnA not found. Run with --download first.")
        return

    # Initialize RAG
    rag = TeleAgentRAG(config_path)
    rag.load_index()

    # Run benchmark
    results = []
    for i, q_data in enumerate(questions):
        if not isinstance(q_data, dict) or 'question' not in q_data:
            continue

        question = q_data['question']
        print(f"[{i+1}/{len(questions)}] {question[:60]}...")

        start_time = time.time()
        try:
            result = rag.query(question)
            latency = time.time() - start_time

            results.append({
                'question': question,
                'answer': result.answer[:200],
                'faithful': result.faithful,
                'attempts': result.attempts,
                'latency': latency,
                'verification_score': result.verification.get('score', 0)
            })
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({
                'question': question,
                'error': str(e)
            })

    # Compute aggregate metrics
    successful = [r for r in results if 'error' not in r]
    if successful:
        avg_latency = np.mean([r['latency'] for r in successful])
        faithfulness_rate = np.mean([r['faithful'] for r in successful])
        avg_verification = np.mean([r['verification_score'] for r in successful])

        print(f"\n{'='*60}")
        print(f"  Benchmark Results ({len(successful)}/{len(results)} successful)")
        print(f"{'='*60}")
        print(f"  Avg Latency:        {avg_latency:.2f}s")
        print(f"  Faithfulness Rate:  {faithfulness_rate:.1%}")
        print(f"  Avg Verif Score:    {avg_verification:.2f}")
        print(f"  Success Rate:       {len(successful)/len(results):.1%}")
        print(f"{'='*60}\n")

        # Save results
        os.makedirs("data/results", exist_ok=True)
        with open("data/results/benchmark.json", 'w') as f:
            json.dump({
                'summary': {
                    'total': len(results),
                    'successful': len(successful),
                    'avg_latency': avg_latency,
                    'faithfulness_rate': faithfulness_rate,
                    'avg_verification_score': avg_verification
                },
                'results': results
            }, f, indent=2)
        print("[*] Results saved to data/results/benchmark.json")
