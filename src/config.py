"""
Configuration for God RLM Endpoint.

Uses pydantic-settings to load configuration from environment variables.
"""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Keys
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")

    # Server Configuration
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    log_level: str = Field(default="info", alias="LOG_LEVEL")

    # RLM Configuration
    default_model: str = Field(default="gpt-4o", alias="DEFAULT_MODEL")
    max_iterations: int = Field(default=30, alias="MAX_ITERATIONS")
    default_backend: str = Field(default="openai", alias="DEFAULT_BACKEND")
    vllm_base_url: str | None = Field(default=None, alias="VLLM_BASE_URL")

    # Folding Configuration
    fold_enabled: bool = Field(default=True, alias="FOLD_ENABLED")
    fold_max_tokens: int = Field(default=128000, alias="FOLD_MAX_TOKENS")
    fold_threshold: float = Field(default=0.95, alias="FOLD_THRESHOLD")
    max_sessions: int = Field(default=10, alias="MAX_SESSIONS")

    # Memory Configuration
    memory_storage_path: str = Field(default="./data/memory", alias="MEMORY_STORAGE_PATH")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


# Singleton instance
settings = Settings()
