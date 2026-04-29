"""
Memory store implementation using ChromaDB for vector storage.

Provides persistent storage for memories with vector similarity search.
"""

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from src.memory.schemas import (
    Memory,
    MemoryConfig,
    MemoryLevel,
    MemorySearchResult,
    MemoryStats,
    MemoryType,
)

try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False


class MemoryStore:
    """
    Hybrid memory store using ChromaDB (vectors) + SQLite (metadata).

    ChromaDB handles vector similarity search, while SQLite stores
    additional metadata and provides fast filtering.
    """

    def __init__(self, config: MemoryConfig | None = None):
        self.config = config or MemoryConfig()
        self._ensure_storage_path()

        # Initialize ChromaDB
        if CHROMADB_AVAILABLE:
            self._init_chromadb()
        else:
            self.chroma_client = None
            self.collection = None

        # Initialize SQLite for metadata
        self._init_sqlite()

    def _ensure_storage_path(self):
        """Ensure storage directory exists."""
        Path(self.config.storage_path).mkdir(parents=True, exist_ok=True)

    def _init_chromadb(self):
        """Initialize ChromaDB client and collection."""
        chroma_path = os.path.join(self.config.storage_path, "chromadb")
        Path(chroma_path).mkdir(parents=True, exist_ok=True)

        self.chroma_client = chromadb.PersistentClient(
            path=chroma_path,
            settings=Settings(anonymized_telemetry=False),
        )

        self.collection = self.chroma_client.get_or_create_collection(
            name="memories",
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )

    def _init_sqlite(self):
        """Initialize SQLite database for metadata."""
        db_path = os.path.join(self.config.storage_path, "memory.db")
        self.db_conn = sqlite3.connect(db_path, check_same_thread=False)
        self.db_conn.row_factory = sqlite3.Row

        # Create tables
        self.db_conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                level TEXT NOT NULL,
                user_id TEXT,
                session_id TEXT,
                source_query TEXT,
                source_response TEXT,
                confidence REAL DEFAULT 1.0,
                importance REAL DEFAULT 0.5,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_accessed TEXT NOT NULL,
                access_count INTEGER DEFAULT 0,
                metadata TEXT DEFAULT '{}'
            )
        """)

        # Create indexes for fast filtering
        self.db_conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_user_id ON memories(user_id)"
        )
        self.db_conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_id ON memories(session_id)"
        )
        self.db_conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_type ON memories(memory_type)"
        )
        self.db_conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_level ON memories(level)"
        )
        self.db_conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_created_at ON memories(created_at)"
        )

        self.db_conn.commit()

    def add(self, memory: Memory, embedding: list[float] | None = None) -> str:
        """
        Add a memory to the store.

        Args:
            memory: The memory to add
            embedding: Pre-computed embedding vector (optional)

        Returns:
            The memory ID
        """
        # Store in SQLite
        self.db_conn.execute(
            """
            INSERT OR REPLACE INTO memories
            (id, content, memory_type, level, user_id, session_id,
             source_query, source_response, confidence, importance,
             created_at, updated_at, last_accessed, access_count, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory.id,
                memory.content,
                memory.memory_type.value,
                memory.level.value,
                memory.user_id,
                memory.session_id,
                memory.source_query,
                memory.source_response,
                memory.confidence,
                memory.importance,
                memory.created_at.isoformat(),
                memory.updated_at.isoformat(),
                memory.last_accessed.isoformat(),
                memory.access_count,
                json.dumps(memory.metadata),
            ),
        )
        self.db_conn.commit()

        # Store embedding in ChromaDB if available
        if CHROMADB_AVAILABLE and self.collection and embedding:
            self.collection.upsert(
                ids=[memory.id],
                embeddings=[embedding],
                metadatas=[{
                    "user_id": memory.user_id or "",
                    "session_id": memory.session_id or "",
                    "memory_type": memory.memory_type.value,
                    "level": memory.level.value,
                    "importance": memory.importance,
                }],
                documents=[memory.content],
            )

        return memory.id

    def get(self, memory_id: str) -> Memory | None:
        """Get a memory by ID."""
        cursor = self.db_conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        )
        row = cursor.fetchone()

        if row:
            return self._row_to_memory(row)
        return None

    def update(self, memory: Memory, embedding: list[float] | None = None) -> bool:
        """Update an existing memory."""
        memory.updated_at = datetime.utcnow()

        cursor = self.db_conn.execute(
            """
            UPDATE memories SET
                content = ?,
                memory_type = ?,
                level = ?,
                confidence = ?,
                importance = ?,
                updated_at = ?,
                metadata = ?
            WHERE id = ?
            """,
            (
                memory.content,
                memory.memory_type.value,
                memory.level.value,
                memory.confidence,
                memory.importance,
                memory.updated_at.isoformat(),
                json.dumps(memory.metadata),
                memory.id,
            ),
        )
        self.db_conn.commit()

        # Update ChromaDB if available
        if CHROMADB_AVAILABLE and self.collection and embedding:
            self.collection.update(
                ids=[memory.id],
                embeddings=[embedding],
                metadatas=[{
                    "user_id": memory.user_id or "",
                    "session_id": memory.session_id or "",
                    "memory_type": memory.memory_type.value,
                    "level": memory.level.value,
                    "importance": memory.importance,
                }],
                documents=[memory.content],
            )

        return cursor.rowcount > 0

    def delete(self, memory_id: str) -> bool:
        """Delete a memory by ID."""
        cursor = self.db_conn.execute(
            "DELETE FROM memories WHERE id = ?", (memory_id,)
        )
        self.db_conn.commit()

        # Remove from ChromaDB if available
        if CHROMADB_AVAILABLE and self.collection:
            try:
                self.collection.delete(ids=[memory_id])
            except Exception:
                pass  # Ignore if not in ChromaDB

        return cursor.rowcount > 0

    def search_by_embedding(
        self,
        embedding: list[float],
        user_id: str | None = None,
        session_id: str | None = None,
        memory_types: list[MemoryType] | None = None,
        levels: list[MemoryLevel] | None = None,
        limit: int = 10,
    ) -> list[MemorySearchResult]:
        """
        Search memories by vector similarity.

        Args:
            embedding: Query embedding vector
            user_id: Filter by user
            session_id: Filter by session
            memory_types: Filter by memory types
            levels: Filter by memory levels
            limit: Maximum results to return

        Returns:
            List of search results with relevance scores
        """
        if not CHROMADB_AVAILABLE or not self.collection:
            # Fallback to SQLite-only search
            return self._sqlite_search(
                user_id=user_id,
                session_id=session_id,
                memory_types=memory_types,
                levels=levels,
                limit=limit,
            )

        # Build ChromaDB where filter
        where_filter = {}
        if user_id:
            where_filter["user_id"] = user_id
        if session_id:
            where_filter["session_id"] = session_id
        if memory_types:
            where_filter["memory_type"] = {"$in": [t.value for t in memory_types]}
        if levels:
            where_filter["level"] = {"$in": [lv.value for lv in levels]}

        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=limit,
            where=where_filter if where_filter else None,
            include=["distances", "metadatas", "documents"],
        )

        # Convert to MemorySearchResult
        search_results = []
        if results["ids"] and results["ids"][0]:
            for i, memory_id in enumerate(results["ids"][0]):
                memory = self.get(memory_id)
                if memory:
                    distance = results["distances"][0][i] if results["distances"] else 0
                    # Convert cosine distance to relevance score (1 - distance)
                    relevance = 1.0 - distance

                    search_results.append(MemorySearchResult(
                        memory=memory,
                        relevance_score=relevance,
                        distance=distance,
                    ))

                    # Update access stats
                    self._update_access(memory_id)

        return search_results

    def _sqlite_search(
        self,
        user_id: str | None = None,
        session_id: str | None = None,
        memory_types: list[MemoryType] | None = None,
        levels: list[MemoryLevel] | None = None,
        limit: int = 10,
    ) -> list[MemorySearchResult]:
        """Fallback search using only SQLite (no vector similarity)."""
        query = "SELECT * FROM memories WHERE 1=1"
        params = []

        if user_id:
            query += " AND user_id = ?"
            params.append(user_id)
        if session_id:
            query += " AND session_id = ?"
            params.append(session_id)
        if memory_types:
            placeholders = ",".join("?" * len(memory_types))
            query += f" AND memory_type IN ({placeholders})"
            params.extend([t.value for t in memory_types])
        if levels:
            placeholders = ",".join("?" * len(levels))
            query += f" AND level IN ({placeholders})"
            params.extend([lv.value for lv in levels])

        query += " ORDER BY importance DESC, created_at DESC LIMIT ?"
        params.append(limit)

        cursor = self.db_conn.execute(query, params)
        results = []

        for row in cursor.fetchall():
            memory = self._row_to_memory(row)
            results.append(MemorySearchResult(
                memory=memory,
                relevance_score=memory.importance,  # Use importance as relevance
                distance=None,
            ))
            self._update_access(memory.id)

        return results

    def get_by_user(
        self,
        user_id: str,
        memory_types: list[MemoryType] | None = None,
        limit: int = 100,
    ) -> list[Memory]:
        """Get all memories for a user."""
        query = "SELECT * FROM memories WHERE user_id = ?"
        params: list[Any] = [user_id]

        if memory_types:
            placeholders = ",".join("?" * len(memory_types))
            query += f" AND memory_type IN ({placeholders})"
            params.extend([t.value for t in memory_types])

        query += " ORDER BY importance DESC, created_at DESC LIMIT ?"
        params.append(limit)

        cursor = self.db_conn.execute(query, params)
        return [self._row_to_memory(row) for row in cursor.fetchall()]

    def get_by_session(
        self,
        session_id: str,
        memory_types: list[MemoryType] | None = None,
        limit: int = 100,
    ) -> list[Memory]:
        """Get all memories for a session."""
        query = "SELECT * FROM memories WHERE session_id = ?"
        params: list[Any] = [session_id]

        if memory_types:
            placeholders = ",".join("?" * len(memory_types))
            query += f" AND memory_type IN ({placeholders})"
            params.extend([t.value for t in memory_types])

        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        cursor = self.db_conn.execute(query, params)
        return [self._row_to_memory(row) for row in cursor.fetchall()]

    def delete_by_user(self, user_id: str) -> int:
        """Delete all memories for a user."""
        # Get IDs first for ChromaDB deletion
        cursor = self.db_conn.execute(
            "SELECT id FROM memories WHERE user_id = ?", (user_id,)
        )
        ids = [row["id"] for row in cursor.fetchall()]

        # Delete from ChromaDB
        if CHROMADB_AVAILABLE and self.collection and ids:
            try:
                self.collection.delete(ids=ids)
            except Exception:
                pass

        # Delete from SQLite
        cursor = self.db_conn.execute(
            "DELETE FROM memories WHERE user_id = ?", (user_id,)
        )
        self.db_conn.commit()

        return cursor.rowcount

    def delete_by_session(self, session_id: str) -> int:
        """Delete all memories for a session."""
        # Get IDs first for ChromaDB deletion
        cursor = self.db_conn.execute(
            "SELECT id FROM memories WHERE session_id = ?", (session_id,)
        )
        ids = [row["id"] for row in cursor.fetchall()]

        # Delete from ChromaDB
        if CHROMADB_AVAILABLE and self.collection and ids:
            try:
                self.collection.delete(ids=ids)
            except Exception:
                pass

        # Delete from SQLite
        cursor = self.db_conn.execute(
            "DELETE FROM memories WHERE session_id = ?", (session_id,)
        )
        self.db_conn.commit()

        return cursor.rowcount

    def get_stats(self) -> MemoryStats:
        """Get statistics about the memory store."""
        stats = MemoryStats()

        # Total memories
        cursor = self.db_conn.execute("SELECT COUNT(*) FROM memories")
        stats.total_memories = cursor.fetchone()[0]

        # By type
        cursor = self.db_conn.execute(
            "SELECT memory_type, COUNT(*) FROM memories GROUP BY memory_type"
        )
        stats.memories_by_type = {row[0]: row[1] for row in cursor.fetchall()}

        # By level
        cursor = self.db_conn.execute(
            "SELECT level, COUNT(*) FROM memories GROUP BY level"
        )
        stats.memories_by_level = {row[0]: row[1] for row in cursor.fetchall()}

        # Unique users
        cursor = self.db_conn.execute(
            "SELECT COUNT(DISTINCT user_id) FROM memories WHERE user_id IS NOT NULL"
        )
        stats.total_users = cursor.fetchone()[0]

        # Unique sessions
        cursor = self.db_conn.execute(
            "SELECT COUNT(DISTINCT session_id) FROM memories WHERE session_id IS NOT NULL"
        )
        stats.total_sessions = cursor.fetchone()[0]

        # Storage size
        db_path = os.path.join(self.config.storage_path, "memory.db")
        if os.path.exists(db_path):
            stats.storage_size_bytes = os.path.getsize(db_path)

        return stats

    def _row_to_memory(self, row: sqlite3.Row) -> Memory:
        """Convert a SQLite row to a Memory object."""
        return Memory(
            id=row["id"],
            content=row["content"],
            memory_type=MemoryType(row["memory_type"]),
            level=MemoryLevel(row["level"]),
            user_id=row["user_id"],
            session_id=row["session_id"],
            source_query=row["source_query"],
            source_response=row["source_response"],
            confidence=row["confidence"],
            importance=row["importance"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            last_accessed=datetime.fromisoformat(row["last_accessed"]),
            access_count=row["access_count"],
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
        )

    def _update_access(self, memory_id: str):
        """Update access stats for a memory."""
        self.db_conn.execute(
            """
            UPDATE memories SET
                last_accessed = ?,
                access_count = access_count + 1
            WHERE id = ?
            """,
            (datetime.utcnow().isoformat(), memory_id),
        )
        self.db_conn.commit()

    def close(self):
        """Close database connections."""
        if self.db_conn:
            self.db_conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
