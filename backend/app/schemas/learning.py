import uuid

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator
)


LearningKind = Literal[
    "summary",
    "quiz",
    "flashcards"
]

Difficulty = Literal[
    "easy",
    "medium",
    "hard"
]

Language = Literal[
    "English",
    "Hindi",
    "Hinglish"
]


class LearningRequest(BaseModel):

    kind: LearningKind

    count: int = Field(
        default=5,
        ge=3,
        le=10
    )

    difficulty: Difficulty = "medium"

    language: Language = "English"

    start_ms: int | None = Field(
        default=None,
        ge=0
    )

    end_ms: int | None = Field(
        default=None,
        gt=0
    )

    @model_validator(mode="after")
    def validate_time_range(self):

        if (
            self.start_ms is None
        ) != (
            self.end_ms is None
        ):

            raise ValueError(
                "Provide both start_ms and end_ms"
            )

        if (
            self.start_ms is not None
            and self.end_ms <= self.start_ms
        ):

            raise ValueError(
                "end_ms must be greater than start_ms"
            )

        return self


# Strict validation for AI-generated objects.

class GeneratedModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )


class GroundedItem(GeneratedModel):

    source_ids: list[str] = Field(
        min_length=1,
        max_length=8
    )


class MapNote(GroundedItem):

    text: str = Field(
        min_length=1,
        max_length=1000
    )


class MapNotes(GeneratedModel):

    notes: list[MapNote] = Field(
        min_length=1,
        max_length=12
    )


class SummaryItem(GroundedItem):

    heading: str = Field(
        min_length=1,
        max_length=200
    )

    explanation: str = Field(
        min_length=1,
        max_length=3000
    )


class QuizItem(GroundedItem):

    question: str = Field(
        min_length=1,
        max_length=1000
    )

    options: list[
        Annotated[str, Field(min_length=1, max_length=500)]
    ] = Field(
        min_length=4,
        max_length=4
    )

    correct_index: int = Field(
        ge=0,
        le=3,
        strict=True
    )

    explanation: str = Field(
        min_length=1,
        max_length=2000
    )

    @field_validator("options")
    @classmethod
    def validate_options(cls, options):

        if len({
            option.strip().casefold()
            for option in options
        }) != 4:

            raise ValueError(
                "Quiz options must be distinct"
            )

        return options


class FlashcardItem(GroundedItem):

    front: str = Field(
        min_length=1,
        max_length=1000
    )

    back: str = Field(
        min_length=1,
        max_length=2000
    )


class SummaryContent(GeneratedModel):

    title: str = Field(
        min_length=1,
        max_length=200
    )

    items: list[SummaryItem]


class QuizContent(GeneratedModel):

    title: str = Field(
        min_length=1,
        max_length=200
    )

    items: list[QuizItem]


class FlashcardContent(GeneratedModel):

    title: str = Field(
        min_length=1,
        max_length=200
    )

    items: list[FlashcardItem]


class LearningResponse(BaseModel):

    id: uuid.UUID

    video_id: uuid.UUID

    kind: LearningKind

    configuration: dict[str, Any]

    content: dict[str, Any]

    sources: list[dict[str, Any]]

    usage: list[dict[str, Any]]

    total_tokens: int | None

    created_at: datetime

    cached: bool = False


OptionIndex = Annotated[
    int,
    Field(
        ge=0,
        le=3,
        strict=True
    )
]


class QuizSubmitRequest(BaseModel):

    answers: list[OptionIndex | None] = Field(
        min_length=3,
        max_length=10
    )


class QuizAttemptResponse(BaseModel):

    id: uuid.UUID

    artifact_id: uuid.UUID

    answers: list[int | None]

    score: int

    total: int

    result: dict[str, Any]

    created_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )