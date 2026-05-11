"""
Context Folding Engine

Based on FoldAgent-main/agents/fold_agent.py:121-141

Implements context folding to handle unlimited context by summarizing
and continuing conversations across sessions.
"""

from dataclasses import dataclass, field
from typing import Callable, Awaitable

import tiktoken

from src.folding.prompts import get_summary_prompt
from src.folding.utils import extract_summary, format_continuation_prompt


@dataclass
class FoldingConfig:
    """Configuration for context folding."""
    max_tokens: int = 128000
    fold_threshold: float = 0.95
    max_sessions: int = 10
    workflow: str = "general"  # "code", "search", or "general"


@dataclass
class FoldingState:
    """State tracking for context folding."""
    session_count: int = 0
    total_original_tokens: int = 0
    current_tokens: int = 0
    last_fold_tokens: int = 0
    summaries: list[str] = field(default_factory=list)
    fold_events: list[dict] = field(default_factory=list)


class ContextFoldingEngine:
    """
    Engine for folding context when it exceeds token limits.

    Based on FoldAgent approach:
    1. Track token usage
    2. When threshold reached, summarize conversation
    3. Create continuation with summary
    4. Continue processing
    """

    def __init__(
        self,
        config: FoldingConfig,
        summarizer: Callable[[list[dict]], Awaitable[str]],
    ):
        """
        Initialize the context folding engine.

        Args:
            config: Folding configuration
            summarizer: Async function to summarize messages using LLM
        """
        self.config = config
        self.summarizer = summarizer
        self.state = FoldingState()

        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self.tokenizer = None

    def count_tokens(self, messages: list[dict]) -> int:
        """Count tokens in a list of messages."""
        if self.tokenizer is None:
            # Fallback: approximate 4 chars per token
            total_chars = sum(
                len(str(msg.get("content", ""))) for msg in messages
            )
            return total_chars // 4

        total = 0
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                total += len(self.tokenizer.encode(content))
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and "text" in item:
                        total += len(self.tokenizer.encode(item["text"]))
        return total

    def should_fold(self, messages: list[dict]) -> bool:
        """
        Check if context should be folded.

        Returns True if:
        - Token count exceeds threshold
        - Haven't reached max sessions
        """
        tokens = self.count_tokens(messages)
        self.state.current_tokens = tokens
        self.state.total_original_tokens = max(
            self.state.total_original_tokens,
            tokens
        )

        threshold_tokens = int(self.config.max_tokens * self.config.fold_threshold)
        if tokens <= threshold_tokens:
            return False
        if self.state.session_count >= self.config.max_sessions:
            return False
        if self.state.session_count == 0:
            return True

        return tokens > self.state.last_fold_tokens + threshold_tokens

    async def fold(self, messages: list[dict]) -> list[dict]:
        """
        Fold the context by summarizing and creating continuation.

        Based on FoldAgent approach:
        1. Roll back last 2 turns (to avoid summarizing incomplete work)
        2. Request summary from LLM
        3. Create continuation with summary as context

        Args:
            messages: Current message history

        Returns:
            New message history with summary context
        """
        # Rollback last 2 turns (as in FoldAgent)
        history_to_summarize = messages[:-2] if len(messages) > 2 else messages

        # Track pre-fold state
        pre_fold_tokens = self.count_tokens(messages)

        # Get summary from LLM
        summary = await self.summarizer(history_to_summarize)

        # Extract summary from tags if present
        summary = extract_summary(summary)

        # Store summary
        self.state.summaries.append(summary)
        self.state.session_count += 1
        self.state.last_fold_tokens = pre_fold_tokens

        # Track fold event
        self.state.fold_events.append({
            "session": self.state.session_count,
            "pre_fold_tokens": pre_fold_tokens,
            "summary_length": len(summary),
        })

        # Create continuation prompt
        continuation = format_continuation_prompt(summary)

        # Return fresh message history with summary as context
        # Include empty assistant message to maintain alternation
        return [
            {"role": "assistant", "content": "I understand. I'll continue from where I left off."},
            {"role": "user", "content": continuation}
        ]

    def get_summary_prompt(self) -> str:
        """Get the summary prompt for the current workflow."""
        return get_summary_prompt(self.config.workflow)

    def get_stats(self) -> dict:
        """Get statistics about the folding process."""
        return {
            "sessions_used": self.state.session_count + 1,
            "total_original_tokens": self.state.total_original_tokens,
            "current_tokens": self.state.current_tokens,
            "compression_ratio": (
                self.state.total_original_tokens / max(self.state.current_tokens, 1)
                if self.state.total_original_tokens > 0 else 1.0
            ),
            "fold_events": self.state.fold_events,
            "summaries_count": len(self.state.summaries),
        }

    def reset(self):
        """Reset the folding state."""
        self.state = FoldingState()
