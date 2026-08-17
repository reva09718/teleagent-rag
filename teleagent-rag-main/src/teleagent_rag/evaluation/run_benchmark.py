"""Production benchmark — run on synthetic TeleQnA data."""

import sys, os, json, yaml, time
sys.path.insert(0, '.')
import numpy as np

from src.teleagent_rag.ingestion.embedder import Embedder
from src.teleagent_rag.ingestion.indexer import VectorStore
from src.teleagent_rag.agents.retrieval_agent import RetrievalAgent
from src.teleagent_rag.agents.generation_agent import GenerationAgent
from src.teleagent_rag.agents.query_agent import QueryAgent

with open('configs/default.yaml', 'r') as f:
    config = yaml.safe_load(f)

print("="*60)
print("  TeleAgent-RAG — Production Benchmark")
print("="*60)

embedder = Embedder(config['models']['embedding']['name'])
store = VectorStore('data/faiss_indexes/main.index', 'data/faiss_indexes/main_meta.json')
store.load()

qa = QueryAgent()
ra = RetrievalAgent(embedder, store, router_path='data/models/nn_router.pt')
ga = GenerationAgent(model_name=config['models']['lightweight']['name'])

with open('data/TeleQnA/extracted/TeleQnA_synthetic.json', 'r') as f:
    data = json.load(f)

questions = [(v['question'], v.get('category', 'unknown')) for v in data.values() if isinstance(v, dict) and 'question' in v]
print("Test queries:", len(questions))

results = []
for i, (q, cat) in enumerate(questions[:5]):
    start = time.time()
    try:
        parsed = qa.parse(q)
        chunks = ra.retrieve(parsed['search_query'], top_k=3)
        answer = ga.generate(q, chunks)
        latency = time.time() - start

        context_text = ' '.join([c['text'] for c in chunks])
        answer_words = [w for w in answer.lower().split() if len(w) > 4]
        if answer_words:
            matches = sum(1 for w in answer_words if w in context_text.lower())
            faith_score = matches / len(answer_words)
        else:
            faith_score = 0.0

        results.append({
            'question': q,
            'category': cat,
            'answer': answer[:200],
            'faithful': faith_score > 0.3,
            'faith_score': faith_score,
            'latency': latency,
            'sources': len(chunks),
        })
        if (i+1) % 10 == 0:
            print("  [{0}/{1}] processed".format(i+1, len(questions)))
    except Exception as e:
        results.append({'question': q, 'category': cat, 'error': str(e)})

successful = [r for r in results if 'error' not in r]
if successful:
    avg_latency = np.mean([r['latency'] for r in successful])
    faith_rate = np.mean([r['faithful'] for r in successful])
    avg_faith = np.mean([r['faith_score'] for r in successful])

    cats = {}
    for r in successful:
        c = r['category']
        if c not in cats:
            cats[c] = {'count': 0, 'faith': 0}
        cats[c]['count'] += 1
        cats[c]['faith'] += r['faith_score']

    print("")
    print("="*60)
    print("  RESULTS ({0}/{1} successful)".format(len(successful), len(results)))
    print("="*60)
    print("  Avg Latency:       {0:.2f}s".format(avg_latency))
    print("  Faithfulness Rate: {0:.1%}".format(faith_rate))
    print("  Avg Faith Score:   {0:.2f}".format(avg_faith))
    print("  Success Rate:      {0:.1%}".format(len(successful)/len(results)))
    print("")
    print("  By Category:")
    for c, v in cats.items():
        avg = v['faith']/v['count'] if v['count'] > 0 else 0
        print("    {0}: {1} queries, avg faith {2:.2f}".format(c, v['count'], avg))
    print("="*60)

    os.makedirs('data/results', exist_ok=True)
    with open('data/results/benchmark.json', 'w') as f:
        json.dump({
            'summary': {
                'total': len(results),
                'successful': len(successful),
                'avg_latency': float(avg_latency),
                'faithfulness_rate': float(faith_rate),
                'avg_faith_score': float(avg_faith),
                'success_rate': len(successful)/len(results),
            },
            'by_category': {c: {'count': v['count'], 'avg_faith': v['faith']/v['count']} for c, v in cats.items()},
            'results': results,
        }, f, indent=2)
    print("Results saved to data/results/benchmark.json")
