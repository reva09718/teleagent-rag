"""Production benchmark — 20 queries with full pipeline."""

import sys, os, json, yaml, time
sys.path.insert(0, '.')
import numpy as np
import torch

print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A")

from src.teleagent_rag.ingestion.embedder import Embedder
from src.teleagent_rag.ingestion.indexer import VectorStore
from src.teleagent_rag.agents.retrieval_agent import RetrievalAgent
from src.teleagent_rag.agents.generation_agent import GenerationAgent
from src.teleagent_rag.agents.query_agent import QueryAgent
from src.teleagent_rag.agents.verification_agent import VerificationAgent

with open('configs/default.yaml', 'r') as f:
    config = yaml.safe_load(f)

print("="*60)
print("  Production Benchmark — 20 Queries")
print("="*60)

# Load models — GPU for fast ones, CPU for slow ones
embedder = Embedder(config['models']['embedding']['name'])
store = VectorStore('data/faiss_indexes/main.index', 'data/faiss_indexes/main_meta.json')
store.load()
qa = QueryAgent()
ra = RetrievalAgent(embedder, store, router_path='data/models/nn_router.pt', use_reranker=True)
ga = GenerationAgent(model_name=config['models']['lightweight']['name'])
va = VerificationAgent()  # CPU

with open('data/TeleQnA/extracted/teleqna_parsed.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

questions = []
for v in data.values():
    if isinstance(v, dict) and 'question' in v:
        questions.append(v)
        if len(questions) >= 20:
            break

print("Test questions:", len(questions))
print("")

results = []
for i, q_data in enumerate(questions):
    q = q_data['question']
    correct = q_data.get('answer', '')
    cat = q_data.get('category', 'unknown')
    
    start = time.time()
    try:
        # Full pipeline: query → retrieve → generate → verify
        parsed = qa.parse(q)
        chunks = ra.retrieve(parsed['search_query'], top_k=5)
        answer = ga.generate(q, chunks, max_new_tokens=100)
        verification = va.verify(answer, chunks)
        latency = time.time() - start

        # Faithfulness from verification agent
        faith_score = verification.get('score', 0.0)
        faithful = verification.get('is_faithful', False)

        # Retrieval quality — check if correct answer terms in context
        ctx = ' '.join([c['text'] for c in chunks])
        correct_terms = correct.lower().split()
        retrieval_hits = sum(1 for t in correct_terms if t in ctx.lower())
        retrieval_score = retrieval_hits / max(len(correct_terms), 1)

        results.append({
            'q': q[:100],
            'cat': cat,
            'correct': correct[:100],
            'answer': answer[:100],
            'faith_score': faith_score,
            'faithful': faithful,
            'retrieval': retrieval_score,
            'latency': latency,
        })
        
        status = "OK" if faithful else "LOW"
        print("[{0:2d}/20] {1:.1f}s faith={2:.2f} ret={3:.2f} [{4}] {5}".format(
            i+1, latency, faith_score, retrieval_score, status, q[:50]))

    except Exception as e:
        latency = time.time() - start
        results.append({'q': q[:100], 'cat': cat, 'error': str(e)[:80], 'latency': latency})
        print("[{0:2d}/20] ERROR: {1}".format(i+1, str(e)[:60]))

# Summary
successful = [r for r in results if 'error' not in r]
if successful:
    avg_lat = np.mean([r['latency'] for r in successful])
    avg_faith = np.mean([r['faith_score'] for r in successful])
    faith_rate = np.mean([1 if r['faithful'] else 0 for r in successful])
    avg_ret = np.mean([r['retrieval'] for r in successful])

    print("")
    print("="*60)
    print("  RESULTS ({0}/{1} successful)".format(len(successful), len(results)))
    print("="*60)
    print("  Avg Latency:       {0:.1f}s".format(avg_lat))
    print("  Faithfulness Rate: {0:.1%}".format(faith_rate))
    print("  Avg Faith Score:   {0:.2f}".format(avg_faith))
    print("  Avg Retrieval:     {0:.2f}".format(avg_ret))
    print("  Success Rate:      {0:.1%}".format(len(successful)/len(results)))
    
    # By category
    cats = {}
    for r in successful:
        c = r['cat']
        if c not in cats:
            cats[c] = {'n': 0, 'faith': 0}
        cats[c]['n'] += 1
        cats[c]['faith'] += r['faith_score']
    print("")
    print("  By Category:")
    for c, v in cats.items():
        avg = v['faith']/v['n'] if v['n'] > 0 else 0
        print("    {0}: {1} queries, avg faith {2:.2f}".format(c, v['n'], avg))
    print("="*60)

    os.makedirs('data/results', exist_ok=True)
    with open('data/results/benchmark_full.json', 'w') as f:
        json.dump({
            'summary': {
                'total': len(results),
                'successful': len(successful),
                'avg_latency': float(avg_lat),
                'faithfulness_rate': float(faith_rate),
                'avg_faith_score': float(avg_faith),
                'avg_retrieval': float(avg_ret),
            },
            'by_category': {c: {'count': v['n'], 'avg_faith': v['faith']/v['n']} for c, v in cats.items()},
            'results': results,
        }, f, indent=2)
    print("Saved to data/results/benchmark_full.json")
