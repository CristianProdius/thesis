"""API routes for God RLM Endpoint."""

from fastapi import APIRouter, Depends, HTTPException

from src.api.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from src.api.dependencies import get_query_service
from src.services import QueryService

router = APIRouter()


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
