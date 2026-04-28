"""
Memory extractor using LLM to extract key facts and insights from conversations.

Uses structured prompts to identify important information worth remembering.
"""

import json
import re
from typing import Any

from src.memory.schemas import (
    ConversationTurn,
    Memory,
    MemoryConfig,
    MemoryLevel,
    MemoryType,
)
from src.rlm.clients import BaseLM, get_client


EXTRACTION_SYSTEM_PROMPT = """You are a memory extraction system. Your job is to analyze conversations and extract important facts, preferences, and insights that should be remembered for future interactions.

Extract memories that are:
1. **Facts**: Concrete information about the user, their projects, preferences, or context
2. **Preferences**: User preferences, coding style, tool choices, etc.
3. **Insights**: Patterns, learnings, or insights derived from the conversation
4. **Context**: Important context that would be helpful in future queries

Rules:
- Extract ONLY information that would be useful in future conversations
- Be specific and concise - each memory should be a single, clear statement
- Avoid redundant or trivial information
- Assign appropriate confidence (0-1) based on how certain the information is
- Assign importance (0-1) based on how useful this would be in future interactions
- Do NOT extract temporary or session-specific information unless it's a learning

Output your extractions as a JSON array with this format:
```json
[
  {
    "content": "The specific fact or preference to remember",
    "type": "fact|preference|insight|context",
    "confidence": 0.9,
    "importance": 0.7
  }
]
```

If there's nothing worth extracting, return an empty array: []"""


EXTRACTION_USER_PROMPT = """Analyze this conversation and extract memories worth remembering:

<conversation>
{conversation}
</conversation>

Query that was asked: {query}

Extract important facts, preferences, and insights. Return as JSON array."""


class MemoryExtractor:
    """
    Extracts memories from conversations using an LLM.

    Uses structured prompts to identify and extract important information
    that should be persisted for future interactions.
    """

    def __init__(
        self,
        config: MemoryConfig | None = None,
        client: BaseLM | None = None,
        backend: str = "openai",
    ):
        self.config = config or MemoryConfig()

        # Initialize or use provided LLM client
        if client:
            self.client = client
        else:
            self.client = get_client(
                backend,
                {"model_name": self.config.extraction_model},
            )

    def extract(
        self,
        conversation: list[ConversationTurn] | list[dict[str, str]],
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
        existing_memories: list[Memory] | None = None,
    ) -> list[Memory]:
        """
        Extract memories from a conversation.

        Args:
            conversation: List of conversation turns
            query: The original query
            user_id: User identifier for the memories
            session_id: Session identifier for the memories
            existing_memories: Existing memories to avoid duplicates

        Returns:
            List of extracted Memory objects
        """
        # Format conversation for the prompt
        conv_text = self._format_conversation(conversation)

        # Build the extraction prompt
        prompt = [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": EXTRACTION_USER_PROMPT.format(
                conversation=conv_text,
                query=query,
            )},
        ]

        # Add existing memories context to avoid duplicates
        if existing_memories:
            existing_text = "\n".join([f"- {m.content}" for m in existing_memories[:20]])
            prompt[1]["content"] += f"\n\nExisting memories (avoid duplicates):\n{existing_text}"

        # Call LLM
        response = self.client.completion(prompt)

        # Parse response
        memories = self._parse_extraction_response(
            response,
            query=query,
            user_id=user_id,
            session_id=session_id,
        )

        # Filter by confidence threshold
        memories = [
            m for m in memories
            if m.confidence >= self.config.min_confidence_threshold
        ]

        # Limit number of memories
        return memories[:self.config.max_memories_per_extraction]

    def extract_from_response(
        self,
        query: str,
        response: str,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> list[Memory]:
        """
        Extract memories from a single query-response pair.

        Convenience method for extracting from a single interaction.
        """
        conversation = [
            ConversationTurn(role="user", content=query),
            ConversationTurn(role="assistant", content=response),
        ]
        return self.extract(
            conversation=conversation,
            query=query,
            user_id=user_id,
            session_id=session_id,
        )

    def extract_from_summary(
        self,
        summary: str,
        workflow: str,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> list[Memory]:
        """
        Extract memories from a folding summary.

        When context folding occurs, the summary contains condensed
        information that should be persisted as memories.
        """
        # Special prompt for summaries
        prompt = [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": f"""This is a context folding summary from a {workflow} workflow.
Extract key facts and insights that should be remembered long-term.

<summary>
{summary}
</summary>

Extract important facts and insights. Return as JSON array."""},
        ]

        response = self.client.completion(prompt)

        memories = self._parse_extraction_response(
            response,
            query=f"[{workflow} summary]",
            user_id=user_id,
            session_id=session_id,
        )

        # Mark summary-derived memories
        for memory in memories:
            memory.memory_type = MemoryType.SUMMARY
            memory.metadata["source"] = "folding_summary"
            memory.metadata["workflow"] = workflow

        return memories

    def _format_conversation(
        self,
        conversation: list[ConversationTurn] | list[dict[str, str]],
    ) -> str:
        """Format conversation for the prompt."""
        lines = []
        for turn in conversation:
            if isinstance(turn, ConversationTurn):
                role = turn.role.upper()
                content = turn.content
            else:
                role = turn.get("role", "unknown").upper()
                content = turn.get("content", "")

            # Truncate very long messages
            if len(content) > 2000:
                content = content[:2000] + "... [truncated]"

            lines.append(f"{role}: {content}")

        return "\n\n".join(lines)

    def _parse_extraction_response(
        self,
        response: str,
        query: str,
        user_id: str | None,
        session_id: str | None,
    ) -> list[Memory]:
        """Parse the LLM extraction response into Memory objects."""
        memories = []

        # Try to extract JSON from the response
        json_match = re.search(r'```json\s*(.*?)\s*```', response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # Try to find raw JSON array
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
            else:
                return memories

        try:
            extracted = json.loads(json_str)
            if not isinstance(extracted, list):
                return memories

            for item in extracted:
                if not isinstance(item, dict) or "content" not in item:
                    continue

                memory_type = self._parse_memory_type(item.get("type", "fact"))

                memory = Memory(
                    content=item["content"],
                    memory_type=memory_type,
                    level=MemoryLevel.USER if user_id else MemoryLevel.SESSION,
                    user_id=user_id,
                    session_id=session_id,
                    source_query=query,
                    confidence=float(item.get("confidence", 0.8)),
                    importance=float(item.get("importance", 0.5)),
                )
                memories.append(memory)

        except json.JSONDecodeError:
            pass

        return memories

    def _parse_memory_type(self, type_str: str) -> MemoryType:
        """Parse memory type string to enum."""
        type_map = {
            "fact": MemoryType.FACT,
            "preference": MemoryType.PREFERENCE,
            "insight": MemoryType.INSIGHT,
            "context": MemoryType.CONTEXT,
            "summary": MemoryType.SUMMARY,
        }
        return type_map.get(type_str.lower(), MemoryType.FACT)


class EmbeddingGenerator:
    """
    Generates embeddings for memory content using OpenAI's embedding API.
    """

    def __init__(
        self,
        config: MemoryConfig | None = None,
        api_key: str | None = None,
    ):
        self.config = config or MemoryConfig()

        # Initialize OpenAI client for embeddings
        try:
            from openai import OpenAI
            import os
            self.openai_client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
            self.available = True
        except Exception:
            self.openai_client = None
            self.available = False

    def generate(self, text: str) -> list[float] | None:
        """Generate embedding for a single text."""
        if not self.available or not self.openai_client:
            return None

        try:
            response = self.openai_client.embeddings.create(
                model=self.config.embedding_model,
                input=text,
            )
            return response.data[0].embedding
        except Exception:
            return None

    def generate_batch(self, texts: list[str]) -> list[list[float] | None]:
        """Generate embeddings for multiple texts."""
        if not self.available or not self.openai_client:
            return [None] * len(texts)

        try:
            response = self.openai_client.embeddings.create(
                model=self.config.embedding_model,
                input=texts,
            )
            return [item.embedding for item in response.data]
        except Exception:
            return [None] * len(texts)
