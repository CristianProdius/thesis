"""
Memory schemas and data models for persistent memory system.

Inspired by mem0ai/mem0 but tailored for RLM + Context Folding architecture.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4


class MemoryType(str, Enum):
    """Types of memories that can be stored."""
    FACT = "fact"           # Extracted facts about user/context
    PREFERENCE = "preference"  # User preferences
    SUMMARY = "summary"     # Conversation summaries (from folding)
    INSIGHT = "insight"     # Derived insights from conversations
    CONTEXT = "context"     # Important context for future queries


class MemoryLevel(str, Enum):
    """Scope level of the memory."""
    USER = "user"           # Persists across all sessions for a user
    SESSION = "session"     # Only within a specific session
    AGENT = "agent"         # Agent-level learning (global)


@dataclass
class Memory:
    """A single memory unit."""

    id: str = field(default_factory=lambda: str(uuid4()))
    content: str = ""                           # The actual memory content
    memory_type: MemoryType = MemoryType.FACT
    level: MemoryLevel = MemoryLevel.USER

    # Ownership
    user_id: str | None = None
    session_id: str | None = None

    # Metadata
    source_query: str | None = None             # Query that generated this memory
    source_response: str | None = None          # Response that generated this memory
    confidence: float = 1.0                     # Confidence score (0-1)
    importance: float = 0.5                     # Importance score (0-1)

    # Timestamps
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    last_accessed: datetime = field(default_factory=datetime.utcnow)
    access_count: int = 0

    # Embedding (computed later)
    embedding: list[float] | None = None

    # Additional metadata
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "id": self.id,
            "content": self.content,
            "memory_type": self.memory_type.value,
            "level": self.level.value,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "source_query": self.source_query,
            "source_response": self.source_response,
            "confidence": self.confidence,
            "importance": self.importance,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "last_accessed": self.last_accessed.isoformat(),
            "access_count": self.access_count,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Memory":
        """Create from dictionary."""
        return cls(
            id=data.get("id", str(uuid4())),
            content=data.get("content", ""),
            memory_type=MemoryType(data.get("memory_type", "fact")),
            level=MemoryLevel(data.get("level", "user")),
            user_id=data.get("user_id"),
            session_id=data.get("session_id"),
            source_query=data.get("source_query"),
            source_response=data.get("source_response"),
            confidence=data.get("confidence", 1.0),
            importance=data.get("importance", 0.5),
            created_at=datetime.fromisoformat(data["created_at"]) if data.get("created_at") else datetime.utcnow(),
            updated_at=datetime.fromisoformat(data["updated_at"]) if data.get("updated_at") else datetime.utcnow(),
            last_accessed=datetime.fromisoformat(data["last_accessed"]) if data.get("last_accessed") else datetime.utcnow(),
            access_count=data.get("access_count", 0),
            metadata=data.get("metadata", {}),
        )


@dataclass
class MemorySearchResult:
    """Result from a memory search."""

    memory: Memory
    relevance_score: float      # How relevant this memory is to the query
    distance: float | None = None  # Vector distance (if applicable)

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory": self.memory.to_dict(),
            "relevance_score": self.relevance_score,
            "distance": self.distance,
        }


@dataclass
class ConversationTurn:
    """A single turn in a conversation (for memory extraction)."""

    role: str           # "user" or "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class MemoryStats:
    """Statistics about the memory system."""

    total_memories: int = 0
    memories_by_type: dict[str, int] = field(default_factory=dict)
    memories_by_level: dict[str, int] = field(default_factory=dict)
    total_users: int = 0
    total_sessions: int = 0
    storage_size_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_memories": self.total_memories,
            "memories_by_type": self.memories_by_type,
            "memories_by_level": self.memories_by_level,
            "total_users": self.total_users,
            "total_sessions": self.total_sessions,
            "storage_size_bytes": self.storage_size_bytes,
        }


@dataclass
class MemoryConfig:
    """Configuration for the memory system."""

    # Storage settings
    storage_path: str = "./data/memory"

    # Embedding settings
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    # Extraction settings
    extraction_model: str = "gpt-4o-mini"
    max_memories_per_extraction: int = 10
    min_confidence_threshold: float = 0.5

    # Retrieval settings
    max_memories_to_retrieve: int = 10
    relevance_threshold: float = 0.3

    # Decay settings (for importance over time)
    enable_decay: bool = True
    decay_rate: float = 0.01  # Per day

    # Deduplication
    dedup_threshold: float = 0.95  # Cosine similarity threshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "storage_path": self.storage_path,
            "embedding_model": self.embedding_model,
            "embedding_dimensions": self.embedding_dimensions,
            "extraction_model": self.extraction_model,
            "max_memories_per_extraction": self.max_memories_per_extraction,
            "min_confidence_threshold": self.min_confidence_threshold,
            "max_memories_to_retrieve": self.max_memories_to_retrieve,
            "relevance_threshold": self.relevance_threshold,
            "enable_decay": self.enable_decay,
            "decay_rate": self.decay_rate,
            "dedup_threshold": self.dedup_threshold,
        }
