import uuid
from typing import Literal
from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator
)

IndexStatus = Literal[
    "pending",
    "chunking",
    "embedding",
    "storing",
    "completed",
    "failed"
]


class IndexRequest(BaseModel):
    force_reindex: bool = False

class IndexResponse(BaseModel):
    video_id: uuid.UUID
    status: IndexStatus
    progress: int
    total_chunks: int
    processed_chunks: int

    embedding_model: str

    error_message: str | None = None

    model_config = ConfigDict(
        from_attributes=True
    )


class SearchRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value:str):
        value = value.strip()

        if not value:
            raise ValueError(
                "Query cannot be empty"
            )
        return value


class ChunkResponse(BaseModel):
    chunk_id: uuid.UUID
    chunk_index: int
    text: str

    start_ms: int
    end_ms: int

    start_timestamp: str
    end_timestamp: str

    token_count: int

    youtube_timestamp_url: str


class SearchResult(ChunkResponse):
    rank: int
    similarity: float


class SearchResponse(BaseModel):
    video_id: uuid.UUID
    query: str
    top_k: int

    total_results: int
    retrieval_time_ms: float

    results: list[SearchResult]


class ChunkListResponse(BaseModel):

    video_id: uuid.UUID

    total_chunks: int
    offset: int
    limit: int

    chunks: list[ChunkResponse]