"""
API schemas for God RLM Endpoint.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request schema for RLM query."""

    context: str | dict[str, Any] | list[dict[str, Any]] = Field(
        ...,
        description="The context to process (any size - will be folded if needed)"
    )
    query: str = Field(
        ...,
        description="The question/task to perform on the context"
    )
    model: str = Field(
        default="gpt-4o",
        description="Model for main reasoning"
    )
    backend: Literal["openai", "anthropic", "openrouter", "vllm"] = Field(
        default="openai",
        description="Backend provider"
    )
    recursive_model: str | None = Field(
        default=None,
        description="Model for recursive sub-queries (defaults to same as main model)"
    )
    fold_enabled: bool = Field(
        default=True,
        description="Enable context folding for large contexts"
    )
    fold_workflow: Literal["code", "search", "general"] = Field(
        default="general",
        description="Workflow type for folding summaries"
    )
    max_iterations: int = Field(
        default=30,
        ge=1,
        le=100,
        description="Maximum iterations for RLM"
    )
    max_tokens: int = Field(
        default=128000,
        ge=1000,
        description="Maximum tokens before folding"
    )
    verbose: bool = Field(
        default=False,
        description="Enable verbose output"
    )
    # Memory settings
    user_id: str | None = Field(
        default=None,
        description="User identifier for persistent memory"
    )
    session_id: str | None = Field(
        default=None,
        description="Session identifier for session-scoped memory"
    )
    memory_enabled: bool = Field(
        default=True,
        description="Enable memory retrieval and storage"
    )
    governance_enabled: bool = Field(
        default=True,
        description="Enable governance orchestration for typed control decisions"
    )
    typed_control_enabled: bool = Field(
        default=True,
        description="Enable typed control action selection"
    )
    reflective_policy_enabled: bool = Field(
        default=True,
        description="Enable reflective policy selection"
    )
    governance_policy: str = Field(
        default="reflective-rule-v1",
        description="Governance policy identifier"
    )


class FoldingStats(BaseModel):
    """Statistics about context folding."""

    sessions_used: int = Field(description="Number of sessions used (1 if no folding)")
    total_original_tokens: int = Field(description="Total original tokens before folding")
    current_tokens: int = Field(description="Current token count")
    compression_ratio: float = Field(description="Compression ratio achieved")
    summaries_count: int = Field(description="Number of summaries generated")


class UsageStats(BaseModel):
    """Model usage statistics."""

    model_usage_summaries: dict[str, dict[str, int]] = Field(
        description="Usage stats per model"
    )


class MemoryStats(BaseModel):
    """Statistics about memory usage in the query."""

    memories_retrieved: int = Field(description="Number of memories retrieved")
    memories_added: int = Field(description="Number of new memories added")
    memory_context_tokens: int = Field(default=0, description="Tokens used for memory context")


class GovernanceActionTrace(BaseModel):
    """Typed governance action record exposed in public responses."""

    action_type: str = Field(description="Typed governance action identifier")
    rationale: str = Field(description="Reason this action was selected")
    parameters: dict[str, Any] = Field(default_factory=dict, description="Typed action parameters")


class GovernanceTraceResponse(BaseModel):
    """Governance trace exposed in query responses."""

    policy_name: str = Field(description="Governance policy label")
    actions: list[GovernanceActionTrace] = Field(description="Ordered governance actions")
    stage_transitions: list[str] = Field(description="Observed governance stage transitions")
    rationale: str = Field(description="High-level governance rationale")


class QueryResponse(BaseModel):
    """Response schema for RLM query."""

    result: str = Field(description="The final answer/result")
    execution_time: float = Field(description="Total execution time in seconds")
    usage: UsageStats = Field(description="Token usage statistics")
    folding: FoldingStats | None = Field(
        default=None,
        description="Folding statistics (if folding enabled)"
    )
    memory: MemoryStats | None = Field(
        default=None,
        description="Memory statistics (if memory enabled)"
    )
    governance: GovernanceTraceResponse | None = Field(
        default=None,
        description="Governance trace for typed control and reflective policy decisions"
    )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(description="Service status")
    version: str = Field(description="Service version")


class ErrorResponse(BaseModel):
    """Error response schema."""

    error: str = Field(description="Error message")
    detail: str | None = Field(default=None, description="Additional error details")
