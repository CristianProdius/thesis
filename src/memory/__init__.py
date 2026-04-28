"""
Persistent Memory System for God RLM Endpoint.

Provides mem0-like memory capabilities for RLM with context folding:
- Automatic memory extraction from conversations
- Vector similarity search for relevant memories
- User and session-level memory scoping
- Integration with context folding for long-term learning

Usage:
    from src.memory import MemoryManager, MemoryConfig

    # Create manager
    manager = MemoryManager()

    # Add memories from a conversation
    manager.add(
        messages=[{"role": "user", "content": "..."}, ...],
        user_id="user123",
    )

    # Search for relevant memories
    results = manager.search("query", user_id="user123")

    # Get formatted context for injection
    context = manager.get_context("query", user_id="user123")
"""

from src.memory.schemas import (
    Memory,
    MemoryConfig,
    MemoryLevel,
    MemorySearchResult,
    MemoryStats,
    MemoryType,
    ConversationTurn,
)
from src.memory.store import MemoryStore
from src.memory.extractor import MemoryExtractor, EmbeddingGenerator
from src.memory.retriever import MemoryRetriever
from src.memory.manager import (
    MemoryManager,
    get_memory_manager,
    reset_memory_manager,
)

__all__ = [
    # Core schemas
    "Memory",
    "MemoryConfig",
    "MemoryLevel",
    "MemorySearchResult",
    "MemoryStats",
    "MemoryType",
    "ConversationTurn",
    # Components
    "MemoryStore",
    "MemoryExtractor",
    "MemoryRetriever",
    "EmbeddingGenerator",
    # Manager
    "MemoryManager",
    "get_memory_manager",
    "reset_memory_manager",
]
