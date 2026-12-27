import uuid

from datetime import datetime
from sqlalchemy import (
    String,
    Integer,
    Text,
    ForeignKey,
    DateTime,
    Index,
    literal_column,
    UniqueConstraint,
    func
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from pgvector.sqlalchemy import Vector

from app.db.base import Base


class TranscriptChunk(Base):

    __tablename__ = "transcript_chunks"

    __table_args__ = (
        UniqueConstraint(
            "video_id",
            "chunk_index",
            name="uq_video_chunk_index"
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
        nullable= False,
        index=True
    )

    chunk_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    text: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    start_ms: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    end_ms: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    token_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    embedding_model: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    embedding: Mapped[list[float]] = mapped_column(
        Vector(1024),
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now()
    )

Index(
    "ix_transcript_chunks_fts",
    func.to_tsvector(
        literal_column("'simple'::regconfig"),
        TranscriptChunk.text
    ),
    postgresql_using="gin"
)