import uuid
from typing import Any
from sqlalchemy import select

from app.db.session import SessionLocal
from app.models import (
    Video,
    Transcript,
    ProcessingJob,
)
from app.services.supadata import get_transcript


def normalize_transcript(
    payload: dict,
) -> tuple[list[dict[str, Any]], str, str | None]:
    content = payload.get("content")
    segments = []

    if isinstance(content, list):
        for item in content:
            text = str(item.get("text", "")).strip()
            if not text:
                continue

            start_ms = int(item.get("offset", 0))
            duration_ms = int(item.get("duration", 0))
            end_ms = start_ms + duration_ms

            segments.append({
                "text": text,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "start_seconds": round(start_ms / 1000, 3),
                "end_seconds": round(end_ms / 1000, 3),
            })
    elif isinstance(content, str) and content.strip():
        segments.append({
            "text": content.strip(),
            "start_ms": 0,
            "end_ms": 0,
            "start_seconds": 0,
            "end_seconds": 0,
        })

    if not segments:
        raise ValueError("No speech content was found in the video")

    full_text = " ".join(segment["text"] for segment in segments)
    language = payload.get("lang")

    return segments, full_text, language


def update_progress(
    db,
    job: ProcessingJob,
    video: Video,
    status: str,
    progress: int,
):
    job.status = status
    job.progress = progress
    video.status = status
    db.commit()


def process_video(job_id: str):
    parsed_job_id = uuid.UUID(str(job_id))

    with SessionLocal() as db:
        job = db.get(ProcessingJob, parsed_job_id)
        if not job:
            return

        video = db.get(Video, job.video_id)
        if not video:
            return

        try:
            # Fetch transcript
            update_progress(db, job, video, "fetching_transcripts", 20)
            payload = get_transcript(video.youtube_url)

            # Normalize transcript
            update_progress(db, job, video, "processing_transcript", 80)
            segments, full_text, language = normalize_transcript(payload)

            # Store transcript (upsert)
            existing = db.scalar(
                select(Transcript).where(Transcript.video_id == video.id)
            )

            if existing:
                existing.full_text = full_text
                existing.segments = segments
                existing.language = language
            else:
                transcript = Transcript(
                    video_id=video.id,
                    full_text=full_text,
                    segments=segments,
                    language=language,
                )
                db.add(transcript)

            # Mark completed
            video.status = "completed"
            video.language = language
            video.error_message = None

            job.status = "completed"
            job.progress = 100
            job.error_message = None

            db.commit()
            print(f"Video processed successfully: {video.id}")

        except Exception as exc:
            db.rollback()

            job = db.get(ProcessingJob, parsed_job_id)
            if not job:
                return

            video = db.get(Video, job.video_id)

            job.status = "failed"
            job.progress = 0
            job.error_message = str(exc)[:1000]

            if video:
                video.status = "failed"
                video.error_message = str(exc)[:1000]

            db.commit()
            print(f"Video processing failed: {exc}")