"""
API routes for God RLM Endpoint.
"""

from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    QueryRequest,
    QueryResponse,
    HealthResponse,
    FoldingStats,
    UsageStats,
    MemoryStats,
)
from src.rlm import RLM
from src.folding import FoldingConfig
from src.memory import MemoryManager, MemoryConfig

router = APIRouter()

# Global memory manager instance
_memory_manager: MemoryManager | None = None


def get_memory_manager() -> MemoryManager:
    """Get or create the global memory manager."""
    global _memory_manager
    if _memory_manager is None:
        config = MemoryConfig(storage_path="./data/memory")
        _memory_manager = MemoryManager(config=config)
    return _memory_manager


@router.post("/v1/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """
    Process a query with RLM, context folding, and persistent memory.

    This endpoint handles unlimited context sizes by automatically
    folding (summarizing) the context when it exceeds token limits.

    Memory features:
    - Retrieves relevant memories before processing
    - Extracts and stores new memories after processing
    - Supports user_id and session_id for scoped memories
    """
    try:
        # Initialize memory tracking
        memory_stats = None
        memories_retrieved = 0
        memories_added = 0
        memory_context_tokens = 0
        memory_context = ""

        # Retrieve relevant memories if enabled
        if request.memory_enabled and (request.user_id or request.session_id):
            memory_manager = get_memory_manager()

            # Get relevant memories for the query
            memory_context = memory_manager.get_context(
                query=request.query,
                user_id=request.user_id,
                session_id=request.session_id,
            )

            if memory_context:
                memories_retrieved = len(memory_manager.search(
                    query=request.query,
                    user_id=request.user_id,
                    session_id=request.session_id,
                ))
                # Estimate tokens (rough: 4 chars per token)
                memory_context_tokens = len(memory_context) // 4

        # Build backend kwargs
        backend_kwargs = {"model_name": request.model}

        # Build recursive backend kwargs if specified
        other_backends = None
        other_backend_kwargs = None
        if request.recursive_model:
            other_backends = [request.backend]
            other_backend_kwargs = [{"model_name": request.recursive_model}]

        # Build folding config
        fold_config = FoldingConfig(
            max_tokens=request.max_tokens,
            workflow=request.fold_workflow,
        ) if request.fold_enabled else None

        # Create RLM instance
        rlm = RLM(
            backend=request.backend,
            backend_kwargs=backend_kwargs,
            fold_enabled=request.fold_enabled,
            fold_config=fold_config,
            max_iterations=request.max_iterations,
            other_backends=other_backends,
            other_backend_kwargs=other_backend_kwargs,
            verbose=request.verbose,
        )

        # Prepare context with memory
        context = request.context
        if memory_context:
            # Prepend memory context to the user's context
            if isinstance(context, str):
                context = f"{memory_context}\n\n---\n\n{context}"
            elif isinstance(context, dict):
                context = {"_memory_context": memory_context, **context}
            elif isinstance(context, list):
                # For message lists, add memory as a system message
                memory_msg = {"role": "system", "content": memory_context}
                context = [memory_msg] + context

        # Execute the query
        result = rlm.completion(
            prompt=context,
            root_prompt=request.query
        )

        # Store memories from this interaction
        if request.memory_enabled and (request.user_id or request.session_id):
            memory_manager = get_memory_manager()

            # Extract and store memories from the conversation
            new_memories = memory_manager.add(
                messages=[
                    {"role": "user", "content": request.query},
                    {"role": "assistant", "content": result.response},
                ],
                query=request.query,
                user_id=request.user_id,
                session_id=request.session_id,
            )
            memories_added = len(new_memories)

            # Also store from folding summaries if any
            if request.fold_enabled:
                fold_data = rlm.get_folding_stats()
                if fold_data and fold_data.get("summaries_count", 0) > 0:
                    # The folding engine stores summaries internally
                    # We extract memories from the final state
                    pass  # Summaries are already incorporated

            memory_stats = MemoryStats(
                memories_retrieved=memories_retrieved,
                memories_added=memories_added,
                memory_context_tokens=memory_context_tokens,
            )

        # Build response
        usage = UsageStats(
            model_usage_summaries={
                model: {
                    "total_calls": stats.total_calls,
                    "total_input_tokens": stats.total_input_tokens,
                    "total_output_tokens": stats.total_output_tokens,
                }
                for model, stats in result.usage_summary.model_usage_summaries.items()
            }
        )

        # Get folding stats if enabled
        folding_stats = None
        if request.fold_enabled:
            fold_data = rlm.get_folding_stats()
            if fold_data:
                folding_stats = FoldingStats(
                    sessions_used=fold_data.get("sessions_used", 1),
                    total_original_tokens=fold_data.get("total_original_tokens", 0),
                    current_tokens=fold_data.get("current_tokens", 0),
                    compression_ratio=fold_data.get("compression_ratio", 1.0),
                    summaries_count=fold_data.get("summaries_count", 0),
                )

        return QueryResponse(
            result=result.response,
            execution_time=result.execution_time,
            usage=usage,
            folding=folding_stats,
            memory=memory_stats,
        )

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
