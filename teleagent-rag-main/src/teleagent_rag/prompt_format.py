"""Shared Llama-3 chat prompt formatting.

The AliMaatouk Tele models do not ship a tokenizer `chat_template`, so
`apply_chat_template` raises. We therefore build the Llama-3 prompt explicitly
and use the SAME format for both LoRA fine-tuning and inference, so a trained
adapter sees the exact prompt shape at runtime that it saw during training.
"""

_BOS = "<|begin_of_text|>"
_SH = "<|start_header_id|>"
_EH = "<|end_header_id|>"
_EOT = "<|eot_id|>"


def _turn(role: str, content: str) -> str:
    return f"{_SH}{role}{_EH}\n\n{content}{_EOT}"


def build_prompt(system: str, user: str, assistant: str = None) -> str:
    """Llama-3 chat string.

    If `assistant` is None, the prompt ends with an open assistant header
    (for generation). If given, the full assistant turn is appended (for
    supervised fine-tuning).
    """
    text = _BOS + _turn("system", system) + _turn("user", user)
    if assistant is None:
        return text + f"{_SH}assistant{_EH}\n\n"
    return text + _turn("assistant", assistant)
