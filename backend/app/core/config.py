from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Phase 1 configuration
    database_url: str
    supadata_api_key: str

    supadata_mode: Literal[
        "native", "auto", "generate"
    ] = "native"

    # Optional Gemini configuration

    gemini_api_key: str | None = None

    # Ollama configuration

    ollama_base_url: str = "http://localhost:11434"

    ollama_timeout: int = Field(
        default=120,
        ge=10
    )

    # Embedding configuration
    embedding_model: str = "bge-m3:latest"

    embedding_dimension: int = Field(default=1024, ge=1)

    chunk_size: int = Field(
        default=400,
        ge=100,
        le=800
    )

    chunk_overlap: int = Field(
        default=80,
        ge=0
    )

    embedding_batch_size: int = Field(
        default=8,
        ge=1,
        le=50
    )

    @model_validator(mode="after")
    def validate_chunk_settings(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "Chunk overlap must be smaller than chunk size"
            )
        return self

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Phase 3: Advanced retrieval

    rrf_k: int = Field(default=60, ge=1)

    reranker_model: str = (
        "cross-encoder/ms-marco-MiniLM-L6-v2"
    )

    reranker_batch_size: int = Field(
        default=4,
        ge=1,
        le=16
    )

settings = Settings()