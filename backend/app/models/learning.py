import uuid

from datetime import datetime
from typing import Any

from sqlalchemy import (
    String,
    Integer,
    DateTime,
    ForeignKey,
    CheckConstraint,
    func
)

from sqlalchemy.dialects.postgresql import UUID, JSONB

from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class LearningArtifact(Base):

    __tablename__ = "learning_artifacts"

    __table_args__ = (
        CheckConstraint(
            "kind IN ('summary', 'quiz', 'flashcards')",
            name="ck_learning_artifact_kind"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )

    video_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("videos.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    kind: Mapped[str] = mapped_column(
        String(20),
        nullable=False
    )

    cache_key: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        nullable=False
    )

    configuration: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False
    )

    content: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False
    )

    sources: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        nullable=False
    )

    usage: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now()
    )


class QuizAttempt(Base):

    __tablename__ = "quiz_attempts"

    __table_args__ = (
        CheckConstraint(
            "score >= 0 AND score <= total AND total > 0",
            name="ck_quiz_attempt_score"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )

    artifact_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "learning_artifacts.id",
            ondelete="CASCADE"
        ),
        nullable=False,
        index=True
    )

    answers: Mapped[list] = mapped_column(
        JSONB,
        nullable=False
    )

    score: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    total: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    result: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now()
    )