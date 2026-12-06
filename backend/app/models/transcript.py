import uuid
from typing import Any

from sqlalchemy import (
    Text,
    String,
    DateTime,
    ForeignKey,
    func
)

from sqlalchemy.dialects.postgresql import (
    UUID,
    JSONB
)

from datetime import datetime

from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

class Transcript(Base):
    __tablename__ = "transcripts"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )

    video_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("videos.id", ondelete="CASCADE"),
        unique=True,
        nullable=False
    )

    language: Mapped[str | None] = mapped_column(
        String(20),
        nullable=True
    )

    full_text: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    segments: Mapped[list[dict[str,Any]]] = mapped_column(
        JSONB,
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now()
    )