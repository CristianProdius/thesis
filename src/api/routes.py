"""API routes for God RLM Endpoint."""

from fastapi import APIRouter, Depends, HTTPException

from src.api.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from src.memory import MemoryManager, MemoryConfig
from src.query import RoutingQueryExecutor
from src.services import QueryService

router = APIRouter()

# Global memory manager instance
_memory_manager: MemoryManager | None = None
_query_service: QueryService | None = None


def get_memory_manager() -> MemoryManager:
    """Get or create the global memory manager."""
    global _memory_manager
    if _memory_manager is None:
        config = MemoryConfig(storage_path="./data/memory")
        _memory_manager = MemoryManager(config=config)
    return _memory_manager


def get_query_service() -> QueryService:
    """Get or create the canonical query service."""
    global _query_service
    if _query_service is None:
        _query_service = QueryService(
            executor=RoutingQueryExecutor(),
            memory_manager_factory=get_memory_manager,
        )
    return _query_service


@router.post("/v1/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    query_service: QueryService = Depends(get_query_service),
) -> QueryResponse:
    """
    Process a query with the canonical query service and persistent memory.

    This endpoint handles unlimited context sizes by automatically
    folding (summarizing) the context when it exceeds token limits.

    Memory features:
    - Retrieves relevant memories before processing
    - Extracts and stores new memories after processing
    - Supports user_id and session_id for scoped memories
    """
    try:
        return await query_service.execute(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="1.0.0"
    )


@router.get("/")
async def root():
    """Root endpoint with service info."""
    return {
        "service": "God RLM Endpoint",
        "description": "Universal RLM-as-a-Service with Context Folding",
        "version": "1.0.0",
        "endpoints": {
            "query": "POST /api/v1/query",
            "health": "GET /api/health",
        }
    }
