"""
Memory API routes for direct memory management.

Provides CRUD operations for memories, similar to mem0 API.
"""

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from src.api.dependencies import MemoryCrudServiceProtocol, get_memory_service
from src.memory import (
    Memory,
    MemoryType,
)

router = APIRouter(prefix="/memory", tags=["memory"])


# Request/Response schemas

class AddMemoryRequest(BaseModel):
    """Request to add a memory directly."""
    content: str = Field(..., description="The memory content")
    memory_type: Literal["fact", "preference", "insight", "context", "summary"] = Field(
        default="fact",
        description="Type of memory"
    )
    user_id: str | None = Field(default=None, description="User identifier")
    session_id: str | None = Field(default=None, description="Session identifier")
    importance: float = Field(default=0.5, ge=0, le=1, description="Importance score")
    metadata: dict[str, Any] | None = Field(default=None, description="Additional metadata")


class AddFromMessagesRequest(BaseModel):
    """Request to add memories extracted from messages."""
    messages: list[dict[str, str]] = Field(
        ...,
        description="Conversation messages to extract memories from"
    )
    query: str | None = Field(default=None, description="The original query")
    user_id: str | None = Field(default=None, description="User identifier")
    session_id: str | None = Field(default=None, description="Session identifier")
    extract: bool = Field(default=True, description="Use LLM to extract memories")


class SearchMemoryRequest(BaseModel):
    """Request to search memories."""
    query: str = Field(..., description="Search query")
    user_id: str | None = Field(default=None, description="Filter by user")
    session_id: str | None = Field(default=None, description="Filter by session")
    memory_types: list[str] | None = Field(default=None, description="Filter by memory types")
    limit: int = Field(default=10, ge=1, le=100, description="Maximum results")


class UpdateMemoryRequest(BaseModel):
    """Request to update a memory."""
    content: str | None = Field(default=None, description="New content")
    importance: float | None = Field(default=None, ge=0, le=1, description="New importance")
    metadata: dict[str, Any] | None = Field(default=None, description="New metadata")


class MemoryResponse(BaseModel):
    """Response containing a single memory."""
    id: str
    content: str
    memory_type: str
    level: str
    user_id: str | None
    session_id: str | None
    confidence: float
    importance: float
    created_at: str
    access_count: int
    metadata: dict[str, Any]


class SearchResultResponse(BaseModel):
    """Response for a search result."""
    memory: MemoryResponse
    relevance_score: float


class StatsResponse(BaseModel):
    """Response containing memory statistics."""
    total_memories: int
    memories_by_type: dict[str, int]
    memories_by_level: dict[str, int]
    total_users: int
    total_sessions: int
    storage_size_bytes: int


class UserProfileResponse(BaseModel):
    """Response containing a user profile."""
    user_id: str
    total_memories: int
    facts: list[str]
    preferences: list[str]
    insights: list[str]


# Helper functions

def memory_to_response(memory: Memory) -> MemoryResponse:
    """Convert a Memory object to a response."""
    return MemoryResponse(
        id=memory.id,
        content=memory.content,
        memory_type=memory.memory_type.value,
        level=memory.level.value,
        user_id=memory.user_id,
        session_id=memory.session_id,
        confidence=memory.confidence,
        importance=memory.importance,
        created_at=memory.created_at.isoformat(),
        access_count=memory.access_count,
        metadata=memory.metadata,
    )


def parse_memory_type(type_str: str) -> MemoryType:
    """Parse a memory type string to enum."""
    type_map = {
        "fact": MemoryType.FACT,
        "preference": MemoryType.PREFERENCE,
        "insight": MemoryType.INSIGHT,
        "context": MemoryType.CONTEXT,
        "summary": MemoryType.SUMMARY,
    }
    return type_map.get(type_str.lower(), MemoryType.FACT)


# API Endpoints

@router.post("/add", response_model=MemoryResponse)
async def add_memory(
    request: AddMemoryRequest,
    memory_service: MemoryCrudServiceProtocol = Depends(get_memory_service),
) -> MemoryResponse:
    """
    Add a single memory directly.

    This stores the memory without LLM extraction - use for
    known facts or preferences you want to store explicitly.
    """
    try:
        memory = memory_service.add_memory(
            content=request.content,
            memory_type=parse_memory_type(request.memory_type),
            user_id=request.user_id,
            session_id=request.session_id,
            importance=request.importance,
            metadata=request.metadata,
        )

        return memory_to_response(memory)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/add-from-messages", response_model=list[MemoryResponse])
async def add_from_messages(
    request: AddFromMessagesRequest,
    memory_service: MemoryCrudServiceProtocol = Depends(get_memory_service),
) -> list[MemoryResponse]:
    """
    Extract and add memories from conversation messages.

    Uses LLM to identify important facts, preferences, and insights
    from the conversation and stores them as memories.
    """
    try:
        memories = memory_service.add(
            messages=request.messages,
            query=request.query,
            user_id=request.user_id,
            session_id=request.session_id,
            extract=request.extract,
        )

        return [memory_to_response(m) for m in memories]

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search", response_model=list[SearchResultResponse])
async def search_memories(
    request: SearchMemoryRequest,
    memory_service: MemoryCrudServiceProtocol = Depends(get_memory_service),
) -> list[SearchResultResponse]:
    """
    Search for relevant memories.

    Uses vector similarity to find memories relevant to the query.
    """
    try:
        # Parse memory types if provided
        memory_types = None
        if request.memory_types:
            memory_types = [parse_memory_type(t) for t in request.memory_types]

        results = memory_service.search(
            query=request.query,
            user_id=request.user_id,
            session_id=request.session_id,
            memory_types=memory_types,
            limit=request.limit,
        )

        return [
            SearchResultResponse(
                memory=memory_to_response(r.memory),
                relevance_score=r.relevance_score,
            )
            for r in results
        ]

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/get/{memory_id}", response_model=MemoryResponse)
async def get_memory(
    memory_id: str,
    memory_service: MemoryCrudServiceProtocol = Depends(get_memory_service),
) -> MemoryResponse:
    """Get a specific memory by ID."""
    try:
        memory = memory_service.get(memory_id)

        if not memory:
            raise HTTPException(status_code=404, detail="Memory not found")

        return memory_to_response(memory)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/list", response_model=list[MemoryResponse])
async def list_memories(
    user_id: str | None = Query(default=None, description="Filter by user"),
    session_id: str | None = Query(default=None, description="Filter by session"),
    memory_type: str | None = Query(default=None, description="Filter by type"),
    limit: int = Query(default=100, ge=1, le=1000, description="Maximum results"),
    memory_service: MemoryCrudServiceProtocol = Depends(get_memory_service),
) -> list[MemoryResponse]:
    """List memories for a user or session."""
    try:
        memory_types = [parse_memory_type(memory_type)] if memory_type else None

        memories = memory_service.get_all(
            user_id=user_id,
            session_id=session_id,
            memory_types=memory_types,
            limit=limit,
        )

        return [memory_to_response(m) for m in memories]

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.put("/update/{memory_id}", response_model=MemoryResponse)
async def update_memory(
    memory_id: str,
    request: UpdateMemoryRequest,
    memory_service: MemoryCrudServiceProtocol = Depends(get_memory_service),
) -> MemoryResponse:
    """Update an existing memory."""
    try:
        memory = memory_service.get(memory_id)

        if not memory:
            raise HTTPException(status_code=404, detail="Memory not found")

        # Update fields
        if request.content is not None:
            memory.content = request.content
        if request.importance is not None:
            memory.importance = request.importance
        if request.metadata is not None:
            memory.metadata = request.metadata

        success = memory_service.update(memory)
        if not success:
            raise HTTPException(status_code=500, detail="Failed to update memory")

        return memory_to_response(memory)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/delete/{memory_id}")
async def delete_memory(
    memory_id: str,
    memory_service: MemoryCrudServiceProtocol = Depends(get_memory_service),
) -> dict[str, bool]:
    """Delete a specific memory."""
    try:
        success = memory_service.delete(memory_id)

        if not success:
            raise HTTPException(status_code=404, detail="Memory not found")

        return {"deleted": True}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/delete-all")
async def delete_all_memories(
    user_id: str | None = Query(default=None, description="Delete by user"),
    session_id: str | None = Query(default=None, description="Delete by session"),
    memory_service: MemoryCrudServiceProtocol = Depends(get_memory_service),
) -> dict[str, int]:
    """Delete all memories for a user or session."""
    try:
        if not user_id and not session_id:
            raise HTTPException(
                status_code=400,
                detail="Must specify either user_id or session_id"
            )

        count = memory_service.delete_all(user_id=user_id, session_id=session_id)

        return {"deleted": count}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats", response_model=StatsResponse)
async def get_stats(
    memory_service: MemoryCrudServiceProtocol = Depends(get_memory_service),
) -> StatsResponse:
    """Get memory system statistics."""
    try:
        stats = memory_service.get_stats()

        return StatsResponse(
            total_memories=stats.total_memories,
            memories_by_type=stats.memories_by_type,
            memories_by_level=stats.memories_by_level,
            total_users=stats.total_users,
            total_sessions=stats.total_sessions,
            storage_size_bytes=stats.storage_size_bytes,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/profile/{user_id}", response_model=UserProfileResponse)
async def get_user_profile(
    user_id: str,
    memory_service: MemoryCrudServiceProtocol = Depends(get_memory_service),
) -> UserProfileResponse:
    """Get a user's memory profile."""
    try:
        profile = memory_service.get_user_profile(user_id)

        return UserProfileResponse(
            user_id=profile["user_id"],
            total_memories=profile["total_memories"],
            facts=profile["facts"],
            preferences=profile["preferences"],
            insights=profile["insights"],
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/context")
async def get_memory_context(
    query: str = Query(..., description="Query to find relevant memories for"),
    user_id: str | None = Query(default=None, description="User identifier"),
    session_id: str | None = Query(default=None, description="Session identifier"),
    memory_service: MemoryCrudServiceProtocol = Depends(get_memory_service),
) -> dict[str, str]:
    """
    Get formatted memory context for a query.

    Returns a formatted string of relevant memories that can be
    injected into prompts.
    """
    try:
        context = memory_service.get_context(
            query=query,
            user_id=user_id,
            session_id=session_id,
        )

        return {"context": context}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
