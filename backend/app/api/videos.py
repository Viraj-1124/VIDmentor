from uuid import UUID
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    status
)
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models import (
    Video,
    Transcript,
    ProcessingJob
)
from app.schemas.video import (
    VideosubmitRequest,
    VideoSubmitResponse,
    JobStatusResponse,
    TranscriptResponse
)
from app.services.yotube import canonicalize_youtube_url
from app.services.ingestion import process_video

router = APIRouter(
    tags=["videos"]
)

@router.post(
    "/videos",
    response_model=VideoSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED
)
def submit_video(
    payload: VideosubmitRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    # validate url
    try:
        youtube_id, canonical_url = (
            canonicalize_youtube_url(
                payload.youtube_url
            )
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    # Check duplicate video
    existing_video = db.scalar(
        select(Video).where(
            Video.youtube_video_id == youtube_id
        )
    )
    if existing_video:
        latest_job = db.scalar(
            select(ProcessingJob)
            .where(
                ProcessingJob.video_id == existing_video.id
            )
            .order_by(
                ProcessingJob.created_at.desc()
            )
        )

        if(
            existing_video.status != "failed"
            and latest_job
        ):
            return VideoSubmitResponse(
                video_id=existing_video.id,
                job_id=latest_job.id,
                status=latest_job.status,
                already_exists=True
            )
        video = existing_video
        video.status = "queued"
        video.error_message = None
    else:
        # create video record
        video = Video(
            youtube_video_id = youtube_id,
            youtube_url = canonical_url,
            status="queued"
        )
        db.add(video)
        db.flush()

    # Create Processing job
    job = ProcessingJob(
        video_id = video.id,
        status = "queued",
        progress=0
    )

    db.add(job)
    db.commit()
    db.refresh(job)

    # Start background processing
    background_tasks.add_task(
        process_video,
        str(job.id)
    )

    return VideoSubmitResponse(
        video_id=video.id,
        job_id = job.id,
        status="queued",
        already_exists=False
    )


@router.get(
    "/jobs/{job_id}",
    response_model=JobStatusResponse
)
def get_job_status(
    job_id: UUID,
    db: Session = Depends(get_db)
):
    job = db.get(
        ProcessingJob,
        job_id
    )

    if not job:
        raise HTTPException(
            status_code=404,
            detail="Processing job not found"
        )

    return JobStatusResponse(
        job_id=job.id,
        video_id=job.video_id,
        status=job.status,
        progress=job.progress,
        error_message=job.error_message
    )

@router.get(
    "/videos/{video_id}/transcript",
    response_model=TranscriptResponse
)
def get_video_transcript(
    video_id: UUID,
    db: Session = Depends(get_db)
):
    video = db.get(
        Video,
        video_id
    )

    if not video:
        raise HTTPException(
            status_code=404,
            detail="video not found"
        )

    transcript = db.scalar(
        select(Transcript).where(
            Transcript.video_id == video_id
        )
    )

    if not transcript:
        raise HTTPException(
            status_code=409,
            detail=f"Transcript not ready. Status: {video.status}"
        )

    return TranscriptResponse(
        video_id=video_id,
        language=transcript.language,
        full_text=transcript.full_text,
        segments=transcript.segments
    )