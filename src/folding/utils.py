"""
Utility functions for context folding.
"""

import re


def extract_summary(text: str) -> str:
    """
    Extract summary content from <summary> tags.

    Based on FoldAgent-main/agents/fold_agent.py extract logic.
    """
    matches = re.findall(r'<summary>(.*?)</summary>', text, re.DOTALL)
    if matches:
        return matches[-1].strip()
    return text.strip()


def count_messages_tokens_approx(messages: list[dict], chars_per_token: float = 4.0) -> int:
    """
    Approximate token count for messages using character-based estimation.

    This is a fallback when tiktoken is not available.
    """
    total_chars = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    total_chars += len(item["text"])
    return int(total_chars / chars_per_token)


def format_continuation_prompt(summary: str) -> str:
    """
    Format a continuation prompt with the summary.
    """
    return (
        f"For this task, you have already made progress in a previous session, "
        f"summarized as follows:\n\n{summary}\n\nNow continue work on it."
    )
