"""
God RLM Endpoint - Main FastAPI Application

Universal RLM-as-a-Service with Context Folding and Persistent Memory.
Process unlimited context by automatically summarizing and continuing.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src import __version__
from src.api.memory_routes import router as memory_router
from src.api.routes import router
from src.config import settings

app = FastAPI(
    title="God RLM Endpoint",
    description="""
## Universal RLM-as-a-Service with Context Folding & Persistent Memory

Process **unlimited context** by automatically summarizing and continuing across sessions.
**Learn and remember** across interactions with built-in persistent memory.
Use DSPy-first query execution with a legacy-compatible RLM fallback for recursive options.

### Features

- **DSPy-first Query Engine**: Default query path with legacy-compatible RLM fallback
- **Recursive Language Model (RLM)**: Iterative reasoning with code execution for compatible requests
- **Context Folding**: Handle unlimited context sizes through intelligent summarization
- **Persistent Memory**: mem0-like memory system for learning across sessions
- **Multi-Model Support**: OpenAI, Anthropic, and more
- **Flexible Workflows**: Code, search, and general-purpose modes

### Quick Start

```python
import requests

# Query with memory enabled
response = requests.post(
    "http://localhost:8000/api/v1/query",
    json={
        "context": "Your large context here...",
        "query": "What is the main topic?",
        "model": "gpt-4o",
        "user_id": "user123",      # Enable persistent memory
        "memory_enabled": True,
        "fold_enabled": True
    }
)
print(response.json()["result"])

# Memories are automatically extracted and stored
# Future queries will retrieve relevant memories
```

### Memory API

```python
# Search memories
response = requests.post(
    "http://localhost:8000/api/memory/search",
    json={
        "query": "What do I know about Python?",
        "user_id": "user123"
    }
)

# Add memory directly
response = requests.post(
    "http://localhost:8000/api/memory/add",
    json={
        "content": "User prefers TypeScript over JavaScript",
        "memory_type": "preference",
        "user_id": "user123"
    }
)
```
""",
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router, prefix="/api")
app.include_router(memory_router, prefix="/api")


@app.on_event("startup")
async def startup_event():
    """Application startup tasks."""
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║                    God RLM Endpoint v{__version__:<23}║
║      DSPy-first RLM Service + Context Folding + Memory       ║
╠══════════════════════════════════════════════════════════════╣
║  Server:     http://{settings.host}:{settings.port}                              ║
║  Docs:       http://{settings.host}:{settings.port}/docs                         ║
║  Health:     http://{settings.host}:{settings.port}/api/health                   ║
║  Memory:     http://{settings.host}:{settings.port}/api/memory/*                 ║
╠══════════════════════════════════════════════════════════════╣
║  Default Model:     {settings.default_model:<20}               ║
║  Max Iterations:    {settings.max_iterations:<20}               ║
║  Folding Enabled:   {str(settings.fold_enabled):<20}               ║
║  Max Tokens:        {settings.fold_max_tokens:<20}               ║
║  Memory Storage:    {settings.memory_storage_path:<20}               ║
╚══════════════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
        reload=True,
    )
