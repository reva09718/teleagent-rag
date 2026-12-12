"""Multi-turn conversation memory for TeleAgent-RAG."""

from typing import List, Dict
from dataclasses import dataclass


@dataclass
class ConversationTurn:
    """Single turn in a conversation."""
    question: str
    answer: str
    sources: List[Dict]
    faithful: bool


class ConversationMemory:
    """Maintains conversation context for multi-turn queries."""

    def __init__(self, max_turns: int = 5):
        self.max_turns = max_turns
        self.turns: List[ConversationTurn] = []

    def add_turn(self, question: str, answer: str, sources: List[Dict], faithful: bool):
        """Add a conversation turn."""
        self.turns.append(ConversationTurn(
            question=question,
            answer=answer,
            sources=sources,
            faithful=faithful
        ))
        # Keep only last N turns
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]

    def get_context(self) -> str:
        """Get conversation context for follow-up questions."""
        if not self.turns:
            return ""

        context_parts = []
        for i, turn in enumerate(self.turns[-3:], 1):  # Last 3 turns
            context_parts.append("Previous Q{0}: {1}".format(i, turn.question))
            if turn.faithful:
                context_parts.append("Previous A{0}: {1}".format(i, turn.answer[:200]))

        return "\n".join(context_parts)

    def get_enhanced_query(self, new_question: str) -> str:
        """Enhance a new question with conversation context."""
        if not self.turns:
            return new_question

        context = self.get_context()
        return "{0}\n\nContext from conversation:\n{1}".format(new_question, context)

    def clear(self):
        """Clear conversation history."""
        self.turns = []

    def __len__(self):
        return len(self.turns)
