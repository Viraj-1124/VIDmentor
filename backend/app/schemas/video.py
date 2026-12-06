from uuid import UUID
from typing import Any
from pydantic import BaseModel, Field

class VideosubmitRequest(BaseModel):
    youtube_url: str = Field(
        min_length=10,
        max_length=2048
    )

class VideoSubmitResponse(BaseModel):
    video_id: UUID
    job_id: UUID
    status: str
    already_exists: bool

class JobStatusResponse(BaseModel):
    job_id: UUID
    video_id: UUID
    status: str
    progress: int
    error_message: str | None

class TranscriptResponse(BaseModel):
    video_id: UUID
    language: str | None
    full_text: str
    segments: list[dict[str, Any]]