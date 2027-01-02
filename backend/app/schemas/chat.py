import uuid

from datetime import datetime
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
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


class ConversationCreate(BaseModel):

    title: str = Field(
        default="New conversation",
        min_length=1,
        max_length=200
    )

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str):

        value = value.strip()

        if not value:

            raise ValueError(
                "Title cannot be empty"
            )

        return value


class ConversationResponse(BaseModel):

    id: uuid.UUID

    video_id: uuid.UUID

    title: str

    revision: int

    created_at: datetime

    updated_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )


class AskRequest(BaseModel):

    request_id: uuid.UUID = Field(
        default_factory=uuid.uuid4
    )

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    method: RetrievalMethod = "hybrid"

    top_k: int = Field(
        default=5,
        ge=1,
        le=10
    )

    candidate_k: int = Field(
        default=12,
        ge=1,
        le=30
    )

    rewrite_followups: bool = True

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str):

        value = value.strip()

        if not value:

            raise ValueError(
                "Question cannot be empty"
            )

        return value

    @model_validator(mode="after")
    def validate_candidate_k(self):

        if self.candidate_k < self.top_k:

            raise ValueError(
                "candidate_k must be >= top_k"
            )

        return self


class Citation(BaseModel):

    source_id: str

    chunk_id: uuid.UUID

    chunk_index: int

    start_ms: int

    end_ms: int

    start_timestamp: str

    end_timestamp: str

    youtube_timestamp_url: str

    excerpt: str


class LLMCall(BaseModel):

    operation: Literal[
        "rewrite",
        "answer"
    ]

    model: str

    usage: dict[str, int]

    latency_ms: float


class AskResponse(BaseModel):

    conversation_id: uuid.UUID

    video_id: uuid.UUID

    request_id: uuid.UUID

    message_id: uuid.UUID

    question: str

    retrieval_query: str

    answer: str

    answerable: bool

    reason: Literal[
        "no_context",
        "insufficient_context",
        "invalid_citations",
        "invalid_output"
    ] | None = None

    citations: list[Citation]

    retrieval_method: RetrievalMethod

    context_token_count: int

    retrieval_time_ms: float

    llm_calls: list[LLMCall]

    total_tokens: int | None

    latency_ms: float

    replayed: bool = False


class MessageResponse(BaseModel):

    id: uuid.UUID

    conversation_id: uuid.UUID

    request_id: uuid.UUID

    position: int

    role: Literal["user", "assistant"]

    content: str

    details: dict[str, Any]

    created_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )