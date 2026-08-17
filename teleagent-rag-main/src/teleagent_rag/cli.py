"""TeleAgent-RAG CLI — Main entry point."""

import argparse


def main():
    parser = argparse.ArgumentParser(
        description="TeleAgent-RAG: Telecom RAN RAG Assistant"
    )
    parser.add_argument("--query", type=str, help="Telecom query to answer")
    parser.add_argument("--anomaly", type=str,
                        help="Alarm log or anomaly text to analyze for root cause")
    parser.add_argument("--kpi", type=str,
                        help="Path to SpotLight O-RAN KPI CSV file to analyze for anomalies")
    parser.add_argument("--config", default="configs/default.yaml", help="Config path")
    parser.add_argument("--download", action="store_true", help="Download datasets")
    parser.add_argument("--index", action="store_true", help="Build FAISS indexes from PDFs")
    parser.add_argument("--eval", action="store_true", help="Run evaluation benchmark")
    parser.add_argument("--mcq", action="store_true",
                        help="Run TeleQnA MCQ accuracy benchmark")
    parser.add_argument("--n", type=int, default=100, help="MCQ sample size")
    parser.add_argument("--baseline", action="store_true",
                        help="MCQ: also run closed-book (no-RAG) baseline")
    parser.add_argument("--ui", action="store_true", help="Launch Gradio UI")

    args = parser.parse_args()

    if args.download:
        from .ingestion.data_downloader import download_all
        download_all(args.config)
    elif args.index:
        import yaml
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        from .ingestion.pdf_parser import ingest_directory
        from .ingestion.embedder import Embedder
        from .ingestion.indexer import VectorStore
        import json

        # Ingest PDFs
        chunks = ingest_directory(
            config['paths']['docs_dir'],
            f"{config['paths']['index_dir']}/chunks.json"
        )
        # Build FAISS index
        embedder = Embedder(config['models']['embedding']['name'])
        texts = [c['text'] for c in chunks]
        embeddings = embedder.embed(texts)
        store = VectorStore(
            f"{config['paths']['index_dir']}/main.index",
            f"{config['paths']['index_dir']}/main_meta.json"
        )
        store.build(embeddings, chunks)
        print(f"[*] Index built with {len(chunks)} chunks")
    elif args.eval:
        from .evaluation.benchmark import run_benchmark
        run_benchmark(args.config)
    elif args.mcq:
        from .evaluation.mcq_benchmark import run
        run(n=args.n, baseline=args.baseline)
    elif args.ui:
        from .ui.app import launch_ui
        launch_ui(args.config)
    elif args.query:
        from .orchestrator import run_query
        result = run_query(args.query, args.config)
        print(result)
    elif args.anomaly:
        from .orchestrator import TeleAgentRAG
        rag = TeleAgentRAG(args.config)
        rag.load_index()
        result = rag.detect_anomaly(args.anomaly)
        out = f"\n{'='*64}\nAnomaly Input: {result.question}\n{'='*64}\n"
        out += f"Root Cause Analysis:\n{result.answer}\n\n"
        out += (f"Verification: score={result.verification.get('score', 0):.2f} | "
                f"faithful={result.faithful} | "
                f"matched_alarms={result.parsed_query.get('matched_alarms', 0)} | "
                f"latency={result.latency:.1f}s\n")
        out += f"\nSources ({len(result.sources)}):\n"
        for src in result.sources:
            out += (f"  [{src.get('doc','')} {src.get('section_id','')}] "
                    f"{src['text']}\n")
        out += f"{'='*64}\n"
        print(out)
    elif args.kpi:
        from .orchestrator import TeleAgentRAG
        from .ingestion.kpi_to_text import convert_csv_to_alarm_text, platform_to_text

        rag = TeleAgentRAG(args.config)
        rag.load_index()

        csv_path = args.kpi
        csv_lower = csv_path.lower()
        print(f"\n[KPI] Loading O-RAN KPI data from {csv_path}...")

        if "platform" in csv_lower:
            print("[KPI] Detected platform KPI file — checking for CPU/thread anomalies...")
            windows = platform_to_text(csv_path)
        else:
            print("[KPI] Detected radio KPI file — checking for radio link anomalies...")
            windows = convert_csv_to_alarm_text(csv_path)

        if not windows:
            print("[KPI] No anomalies detected in the KPI data.")
            return

        print(f"[KPI] Found {len(windows)} anomaly windows\n")

        for i, w in enumerate(windows[:5]):
            print(f"{'='*64}")
            print(f"[KPI] Anomaly window {w['window']} ({w['timestamp']}):")
            print(f"  {w['text']}")
            print(f"{'='*64}")

            result = rag.detect_anomaly(w["text"])
            print(f"Root Cause Analysis:\n{result.answer}\n")
            print(f"Verification: score={result.verification.get('score', 0):.2f} | "
                  f"faithful={result.faithful} | "
                  f"matched_alarms={result.parsed_query.get('matched_alarms', 0)} | "
                  f"latency={result.latency:.1f}s\n")
            if i < min(len(windows), 5) - 1:
                print()
        if len(windows) > 5:
            print(f"... and {len(windows) - 5} more anomaly windows (showing first 5)")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
