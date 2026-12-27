import uuid

from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator
)


RetrievalMethod = Literal[
    "dense",
    "lexical",
    "hybrid",
    "reranked"
]


class RetrievalRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=2000
    )

    method: RetrievalMethod = "hybrid"

    top_k: int = Field(
        default=5,
        ge=1,
        le=20
    )

    candidate_k: int = Field(
        default=12,
        ge=1,
        le=30
    )

    max_context_tokens: int = Field(
        default=1500,
        ge=100,
        le=8000
    )

    overlap_threshold: float = Field(
        default=0.65,
        gt=0,
        le=1
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str):

        value = value.strip()

        if not value:

            raise ValueError(
                "Query cannot be empty"
            )

        return value

    @model_validator(mode="after")
    def validate_retrieval_settings(self):

        if self.candidate_k < self.top_k:

            raise ValueError(
                "candidate_k must be greater than "
                "or equal to top_k"
            )

        return self


class RetrievedChunk(BaseModel):

    rank: int

    chunk_id: uuid.UUID

    chunk_index: int

    text: str

    start_ms: int

    end_ms: int

    start_timestamp: str

    end_timestamp: str

    youtube_timestamp_url: str

    dense_rank: int | None = None

    dense_similarity: float | None = None

    lexical_rank: int | None = None

    lexical_score: float | None = None

    rrf_score: float

    rerank_score: float | None = None


class RetrievalResponse(BaseModel):

    video_id: uuid.UUID

    query: str

    method: RetrievalMethod

    top_k: int

    candidate_k: int

    dense_candidates: int

    lexical_candidates: int

    fused_candidates: int

    total_results: int

    retrieval_time_ms: float

    timings_ms: dict[str, float]

    results: list[RetrievedChunk]

    context_chunks: list[RetrievedChunk]

    context_token_count: int