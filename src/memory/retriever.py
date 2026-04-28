"""
Memory retriever for finding relevant memories for a query.

Combines vector similarity search with importance-based ranking.
"""

from datetime import datetime, timedelta
from typing import Any

from src.memory.extractor import EmbeddingGenerator
from src.memory.schemas import (
    Memory,
    MemoryConfig,
    MemoryLevel,
    MemorySearchResult,
    MemoryType,
)
from src.memory.store import MemoryStore


class MemoryRetriever:
    """
    Retrieves relevant memories for a given query.

    Uses vector similarity search combined with importance scoring
    and optional time decay.
    """

    def __init__(
        self,
        store: MemoryStore,
        config: MemoryConfig | None = None,
        embedding_generator: EmbeddingGenerator | None = None,
    ):
        self.store = store
        self.config = config or MemoryConfig()
        self.embedding_generator = embedding_generator or EmbeddingGenerator(config)

    def retrieve(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
        memory_types: list[MemoryType] | None = None,
        levels: list[MemoryLevel] | None = None,
        limit: int | None = None,
        include_session_memories: bool = True,
    ) -> list[MemorySearchResult]:
        """
        Retrieve relevant memories for a query.

        Args:
            query: The query to find relevant memories for
            user_id: Filter by user
            session_id: Filter by session
            memory_types: Filter by memory types
            levels: Filter by memory levels
            limit: Maximum memories to return
            include_session_memories: Also include session-level memories

        Returns:
            List of relevant memories with scores
        """
        limit = limit or self.config.max_memories_to_retrieve
        results = []

        # Generate embedding for query
        query_embedding = self.embedding_generator.generate(query)

        if query_embedding:
            # Vector similarity search
            results = self.store.search_by_embedding(
                embedding=query_embedding,
                user_id=user_id,
                session_id=session_id if include_session_memories else None,
                memory_types=memory_types,
                levels=levels,
                limit=limit * 2,  # Get more for re-ranking
            )
        else:
            # Fallback to non-vector search
            results = self.store._sqlite_search(
                user_id=user_id,
                session_id=session_id if include_session_memories else None,
                memory_types=memory_types,
                levels=levels,
                limit=limit * 2,
            )

        # Apply time decay if enabled
        if self.config.enable_decay:
            results = self._apply_time_decay(results)

        # Re-rank by combined score
        results = self._rerank(results)

        # Filter by relevance threshold
        results = [
            r for r in results
            if r.relevance_score >= self.config.relevance_threshold
        ]

        return results[:limit]

    def retrieve_for_context(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """
        Retrieve memories and format them for injection into context.

        Returns a formatted string that can be prepended to the system prompt.
        """
        memories = self.retrieve(
            query=query,
            user_id=user_id,
            session_id=session_id,
        )

        if not memories:
            return ""

        # Format memories by type
        formatted_sections = []

        # Group by type
        by_type: dict[str, list[MemorySearchResult]] = {}
        for result in memories:
            type_name = result.memory.memory_type.value
            if type_name not in by_type:
                by_type[type_name] = []
            by_type[type_name].append(result)

        # Format each type
        type_headers = {
            "fact": "Known Facts",
            "preference": "User Preferences",
            "insight": "Previous Insights",
            "context": "Relevant Context",
            "summary": "Previous Summaries",
        }

        for type_name, type_memories in by_type.items():
            header = type_headers.get(type_name, type_name.title())
            items = [f"- {m.memory.content}" for m in type_memories]
            section = f"## {header}\n" + "\n".join(items)
            formatted_sections.append(section)

        return "# Relevant Memories\n\n" + "\n\n".join(formatted_sections)

    def get_user_profile(self, user_id: str) -> dict[str, Any]:
        """
        Build a user profile from their stored memories.

        Returns a structured profile with preferences and known facts.
        """
        memories = self.store.get_by_user(user_id, limit=100)

        profile = {
            "user_id": user_id,
            "total_memories": len(memories),
            "facts": [],
            "preferences": [],
            "insights": [],
        }

        for memory in memories:
            if memory.memory_type == MemoryType.FACT:
                profile["facts"].append(memory.content)
            elif memory.memory_type == MemoryType.PREFERENCE:
                profile["preferences"].append(memory.content)
            elif memory.memory_type == MemoryType.INSIGHT:
                profile["insights"].append(memory.content)

        return profile

    def _apply_time_decay(
        self,
        results: list[MemorySearchResult],
    ) -> list[MemorySearchResult]:
        """Apply time-based decay to memory scores."""
        now = datetime.utcnow()

        for result in results:
            # Calculate days since last access
            days_since_access = (now - result.memory.last_accessed).days

            # Apply exponential decay
            decay_factor = (1 - self.config.decay_rate) ** days_since_access

            # Combine with access frequency boost
            access_boost = min(1.0 + (result.memory.access_count * 0.05), 1.5)

            # Update relevance score
            result.relevance_score *= decay_factor * access_boost

        return results

    def _rerank(
        self,
        results: list[MemorySearchResult],
    ) -> list[MemorySearchResult]:
        """Re-rank results by combined score."""
        for result in results:
            # Combined score: 60% relevance + 40% importance
            combined_score = (
                0.6 * result.relevance_score +
                0.4 * result.memory.importance
            )
            result.relevance_score = combined_score

        # Sort by combined score
        results.sort(key=lambda r: r.relevance_score, reverse=True)

        return results

    def find_similar(
        self,
        memory: Memory,
        limit: int = 5,
    ) -> list[MemorySearchResult]:
        """Find memories similar to a given memory."""
        embedding = self.embedding_generator.generate(memory.content)

        if embedding:
            results = self.store.search_by_embedding(
                embedding=embedding,
                user_id=memory.user_id,
                limit=limit + 1,  # +1 to exclude the memory itself
            )
            # Filter out the memory itself
            return [r for r in results if r.memory.id != memory.id][:limit]

        return []

    def deduplicate(
        self,
        memories: list[Memory],
        existing_memories: list[Memory] | None = None,
    ) -> list[Memory]:
        """
        Remove duplicate or near-duplicate memories.

        Uses embedding similarity to detect duplicates.
        """
        if not memories:
            return []

        # Generate embeddings for all memories
        all_memories = memories + (existing_memories or [])
        texts = [m.content for m in all_memories]
        embeddings = self.embedding_generator.generate_batch(texts)

        # Check for duplicates using cosine similarity
        unique_memories = []
        unique_embeddings = []

        for i, memory in enumerate(memories):
            embedding = embeddings[i]
            if embedding is None:
                unique_memories.append(memory)
                continue

            is_duplicate = False

            # Check against existing memories
            if existing_memories:
                for j, existing in enumerate(existing_memories):
                    existing_embedding = embeddings[len(memories) + j]
                    if existing_embedding:
                        similarity = self._cosine_similarity(embedding, existing_embedding)
                        if similarity >= self.config.dedup_threshold:
                            is_duplicate = True
                            break

            # Check against already-added unique memories
            if not is_duplicate:
                for unique_embedding in unique_embeddings:
                    similarity = self._cosine_similarity(embedding, unique_embedding)
                    if similarity >= self.config.dedup_threshold:
                        is_duplicate = True
                        break

            if not is_duplicate:
                unique_memories.append(memory)
                unique_embeddings.append(embedding)

        return unique_memories

    def _cosine_similarity(
        self,
        vec1: list[float],
        vec2: list[float],
    ) -> float:
        """Calculate cosine similarity between two vectors."""
        if len(vec1) != len(vec2):
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = sum(a * a for a in vec1) ** 0.5
        norm2 = sum(b * b for b in vec2) ** 0.5

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)
