"""Gradio UI for TeleAgent-RAG."""

import yaml
import gradio as gr


def launch_ui(config_path: str = "configs/default.yaml"):
    """Launch the Gradio chat interface."""
    from ..orchestrator import TeleAgentRAG

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print("[*] Loading TeleAgent-RAG for UI...")
    rag = TeleAgentRAG(config_path)
    rag.load_index()
    print("[*] Ready!")

    def chat(message, history):
        """Chat function for Gradio."""
        result = rag.query(message)

        response = result.answer

        if result.grounded and result.sources:
            response += "\n\n**Sources (3GPP):**\n"
            for i, src in enumerate(result.sources[:3]):
                tag = f"{src.get('doc','')} {src.get('section_id','')}".strip()
                response += f"\n[{i+1}] {src['text'][:150]}..."
                if tag:
                    response += f" — *{tag}*"
        else:
            response += ("\n\n_Note: this question is outside the indexed 3GPP "
                         "specs (TS 38.331 / TS 38.300); answered from the model's "
                         "general telecom knowledge._")

        faithfulness = "Yes" if result.faithful else "No"
        response += (f"\n\n*Grounded: {'Yes' if result.grounded else 'No'} "
                     f"(relevance {result.relevance:.2f}) | "
                     f"Faithfulness: {faithfulness} "
                     f"(score {result.verification.get('score', 0):.2f}) | "
                     f"Attempts: {result.attempts} | "
                     f"Latency: {result.latency:.1f}s*")

        return response

    demo = gr.ChatInterface(
        fn=chat,
        title="TeleAgent-RAG",
        description="Telecom RAN RAG Assistant — Ask questions about 3GPP, O-RAN, 5G protocols",
        examples=[
            "What is RRC Reconfiguration?",
            "How does the Random Access Procedure work?",
            "What happens during a handover in 5G?",
            "What is EN-DC and how does it work?",
            "What is beam failure recovery?",
        ],
        theme=gr.themes.Soft()
    )

    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)
