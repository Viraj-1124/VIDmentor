from typing import Literal

from pydantic import Field, model_validator
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # configuration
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

    # Advanced retrieval

    rrf_k: int = Field(default=60, ge=1)

    reranker_model: str = (
        "cross-encoder/ms-marco-MiniLM-L6-v2"
    )

    reranker_batch_size: int = Field(
        default=4,
        ge=1,
        le=16
    )

    # DeepSeek configuration
    deepseek_api_key: SecretStr | None = None

    deepseek_model: str = "deepseek-flash"

    deepseek_timeout: int = Field(
        default=90,
        ge=10,
        le=180
    )

    deepseek_max_tokens: int = Field(
        default=1000,
        ge=128,
        le=4096
    )

    # RAG configuration

    rag_context_tokens: int = Field(
        default=1500,
        ge=400,
        le=8000
    )

    rag_history_messages: int = Field(
        default=6,
        ge=0,
        le=20
    )

    # Learning intelligence

    learning_batch_tokens: int = Field(
        default=2400,
        ge=800,
        le=6000
    )

    learning_max_batches: int = Field(
        default=4,
        ge=1,
        le=8
    )

    learning_map_max_tokens: int = Field(
        default=1000,
        ge=256,
        le=2000
    )

    learning_output_max_tokens: int = Field(
        default=2500,
        ge=512,
        le=4096
    )

settings = Settings()