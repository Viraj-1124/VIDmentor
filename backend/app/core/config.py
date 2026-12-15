from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings,SettingsConfigDict

class Settings(BaseSettings):
    database_url: str
    supadata_api_key: str

    supadata_mode: Literal[
        "native",
        "auto",
        "generate"
    ] = "native"

    gemini_api_key: str

    embedding_model: Literal[
        "gemini-embedding-001",
    ] = "gemini-embedding-001"

    embedding_dimension: Literal[768] = 768

    chunk_size: int = Field(default = 400, ge=100, le=800)

    chunk_overlap: int = Field(default=80, ge=0)

    embedding_batch_size: int = Field(
        default=16, ge=1, le=50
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

settings = Settings()