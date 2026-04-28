"""
Memory Manager - High-level interface for the memory system.

Provides a simple API for adding, retrieving, and managing memories,
combining the store, extractor, and retriever components.
"""

from typing import Any

from src.memory.extractor import EmbeddingGenerator, MemoryExtractor
from src.memory.retriever import MemoryRetriever
from src.memory.schemas import (
    ConversationTurn,
    Memory,
    MemoryConfig,
    MemoryLevel,
    MemorySearchResult,
    MemoryStats,
    MemoryType,
)
from src.memory.store import MemoryStore


class MemoryManager:
    """
    High-level interface for the memory system.

    Provides a simple API similar to mem0:
    - add(): Extract and store memories from conversations
    - search(): Find relevant memories for a query
    - get(): Get specific memories
    - delete(): Remove memories

    Example usage:
        manager = MemoryManager()

        # After a conversation
        manager.add(
            messages=[
                {"role": "user", "content": "I prefer Python for backend"},
                {"role": "assistant", "content": "Great choice!"},
            ],
            user_id="user123",
        )

        # Before a new query
        relevant = manager.search("What language should I use?", user_id="user123")
    """

    def __init__(
        self,
        config: MemoryConfig | None = None,
        backend: str = "openai",
    ):
        self.config = config or MemoryConfig()
        self.backend = backend

        # Initialize components
        self.store = MemoryStore(self.config)
        self.embedding_generator = EmbeddingGenerator(self.config)
        self.extractor = MemoryExtractor(self.config, backend=backend)
        self.retriever = MemoryRetriever(
            store=self.store,
            config=self.config,
            embedding_generator=self.embedding_generator,
        )

    def add(
        self,
        messages: list[dict[str, str]] | list[ConversationTurn],
        query: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        extract: bool = True,
    ) -> list[Memory]:
        """
        Add memories from a conversation.

        Args:
            messages: Conversation messages
            query: The original query (extracted from messages if not provided)
            user_id: User identifier
            session_id: Session identifier
            extract: Whether to use LLM to extract memories (vs storing raw)

        Returns:
            List of added memories
        """
        # Extract query from messages if not provided
        if query is None:
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    query = msg.get("content", "")
                    break
                elif isinstance(msg, ConversationTurn) and msg.role == "user":
                    query = msg.content
                    break
            query = query or ""

        if extract:
            # Get existing memories to avoid duplicates
            existing = self.store.get_by_user(user_id, limit=50) if user_id else []

            # Extract memories using LLM
            memories = self.extractor.extract(
                conversation=messages,
                query=query,
                user_id=user_id,
                session_id=session_id,
                existing_memories=existing,
            )

            # Deduplicate
            memories = self.retriever.deduplicate(memories, existing)
        else:
            # Store raw conversation as a single context memory
            content = self._format_messages(messages)
            memories = [Memory(
                content=content,
                memory_type=MemoryType.CONTEXT,
                level=MemoryLevel.USER if user_id else MemoryLevel.SESSION,
                user_id=user_id,
                session_id=session_id,
                source_query=query,
            )]

        # Generate embeddings and store
        stored_memories = []
        for memory in memories:
            embedding = self.embedding_generator.generate(memory.content)
            self.store.add(memory, embedding)
            stored_memories.append(memory)

        return stored_memories

    def add_memory(
        self,
        content: str,
        memory_type: MemoryType = MemoryType.FACT,
        user_id: str | None = None,
        session_id: str | None = None,
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> Memory:
        """
        Add a single memory directly (without extraction).

        Args:
            content: The memory content
            memory_type: Type of memory
            user_id: User identifier
            session_id: Session identifier
            importance: Importance score (0-1)
            metadata: Additional metadata

        Returns:
            The stored memory
        """
        memory = Memory(
            content=content,
            memory_type=memory_type,
            level=MemoryLevel.USER if user_id else MemoryLevel.SESSION,
            user_id=user_id,
            session_id=session_id,
            importance=importance,
            metadata=metadata or {},
        )

        embedding = self.embedding_generator.generate(content)
        self.store.add(memory, embedding)

        return memory

    def add_from_summary(
        self,
        summary: str,
        workflow: str,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> list[Memory]:
        """
        Add memories extracted from a folding summary.

        Called automatically when context folding occurs.
        """
        memories = self.extractor.extract_from_summary(
            summary=summary,
            workflow=workflow,
            user_id=user_id,
            session_id=session_id,
        )

        stored_memories = []
        for memory in memories:
            embedding = self.embedding_generator.generate(memory.content)
            self.store.add(memory, embedding)
            stored_memories.append(memory)

        return stored_memories

    def search(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
        memory_types: list[MemoryType] | None = None,
        limit: int | None = None,
    ) -> list[MemorySearchResult]:
        """
        Search for relevant memories.

        Args:
            query: The search query
            user_id: Filter by user
            session_id: Filter by session
            memory_types: Filter by memory types
            limit: Maximum results

        Returns:
            List of relevant memories with scores
        """
        return self.retriever.retrieve(
            query=query,
            user_id=user_id,
            session_id=session_id,
            memory_types=memory_types,
            limit=limit,
        )

    def get_context(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """
        Get formatted memory context for injection into prompts.

        Returns a formatted string of relevant memories that can be
        prepended to the system prompt.
        """
        return self.retriever.retrieve_for_context(
            query=query,
            user_id=user_id,
            session_id=session_id,
        )

    def get(self, memory_id: str) -> Memory | None:
        """Get a specific memory by ID."""
        return self.store.get(memory_id)

    def get_all(
        self,
        user_id: str | None = None,
        session_id: str | None = None,
        memory_types: list[MemoryType] | None = None,
        limit: int = 100,
    ) -> list[Memory]:
        """Get all memories for a user or session."""
        if user_id:
            return self.store.get_by_user(user_id, memory_types, limit)
        elif session_id:
            return self.store.get_by_session(session_id, memory_types, limit)
        else:
            # Get all (limited)
            return self.store._sqlite_search(
                memory_types=memory_types,
                limit=limit,
            )

    def update(self, memory: Memory) -> bool:
        """Update an existing memory."""
        embedding = self.embedding_generator.generate(memory.content)
        return self.store.update(memory, embedding)

    def delete(self, memory_id: str) -> bool:
        """Delete a specific memory."""
        return self.store.delete(memory_id)

    def delete_all(
        self,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Delete all memories for a user or session."""
        if user_id:
            return self.store.delete_by_user(user_id)
        elif session_id:
            return self.store.delete_by_session(session_id)
        return 0

    def get_user_profile(self, user_id: str) -> dict[str, Any]:
        """Get a structured profile for a user based on their memories."""
        return self.retriever.get_user_profile(user_id)

    def get_stats(self) -> MemoryStats:
        """Get statistics about the memory store."""
        return self.store.get_stats()

    def _format_messages(
        self,
        messages: list[dict[str, str]] | list[ConversationTurn],
    ) -> str:
        """Format messages as a string."""
        lines = []
        for msg in messages:
            if isinstance(msg, dict):
                role = msg.get("role", "unknown")
                content = msg.get("content", "")
            else:
                role = msg.role
                content = msg.content
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    def close(self):
        """Close the memory manager and release resources."""
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


# Global instance for convenience
_default_manager: MemoryManager | None = None


def get_memory_manager(
    config: MemoryConfig | None = None,
    backend: str = "openai",
) -> MemoryManager:
    """
    Get or create the default memory manager instance.

    For simple use cases, this provides a singleton-like interface.
    """
    global _default_manager

    if _default_manager is None:
        _default_manager = MemoryManager(config=config, backend=backend)

    return _default_manager


def reset_memory_manager():
    """Reset the default memory manager (useful for testing)."""
    global _default_manager
    if _default_manager:
        _default_manager.close()
        _default_manager = None
