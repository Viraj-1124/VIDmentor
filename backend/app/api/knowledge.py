import time
import uuid

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Query
)

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db

from app.models.video import Video
from app.models.transcript import Transcript
from app.models.chunks import TranscriptChunk
from app.models.knowledge_index import KnowledgeIndex

from app.schemas.knowledge import (
    IndexRequest,
    IndexResponse,
    SearchRequest,
    SearchResponse,
    ChunkListResponse
)

from app.services.indexing import index_video

from app.services.retrieval import (
    semantic_search,
    format_timestamp
)

from app.services.embeddings import EmbeddingError


router = APIRouter(
    tags=["Knowledge"]
)


ACTIVE_STATUSES = {
    "pending",
    "chunking",
    "embedding",
    "storing"
}


def timestamp_url(
    youtube_video_id: str,
    start_ms: int
) -> str:

    seconds = start_ms // 1000

    return (
        "https://www.youtube.com/watch"
        f"?v={youtube_video_id}&t={seconds}s"
    )


# -----------------------------------
# 1. Start knowledge indexing
# -----------------------------------

@router.post(
    "/videos/{video_id}/index",
    response_model=IndexResponse,
    status_code=202
)
def start_indexing(
    video_id: uuid.UUID,
    request: IndexRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):

    # Lock the video row to prevent simultaneous
    # requests from creating duplicate index jobs.

    video = db.execute(
        select(Video)
        .where(Video.id == video_id)
        .with_for_update()
    ).scalar_one_or_none()

    if video is None:

        raise HTTPException(
            status_code=404,
            detail="Video not found"
        )

    if video.status != "completed":

        raise HTTPException(
            status_code=409,
            detail="Video ingestion is not completed"
        )

    transcript = db.execute(
        select(Transcript).where(
            Transcript.video_id == video_id
        )
    ).scalar_one_or_none()

    if transcript is None or not transcript.segments:

        raise HTTPException(
            status_code=409,
            detail="Transcript is not ready"
        )

    index = db.get(
        KnowledgeIndex,
        video_id
    )

    if index is not None:

        if index.status in ACTIVE_STATUSES:
            return index

        if (
            index.status == "completed"
            and not request.force_reindex
            and index.embedding_model
            == settings.embedding_model
        ):
            return index

        # Retry a failed job or rebuild an index.

        index.status = "pending"
        index.progress = 0
        index.total_chunks = 0
        index.processed_chunks = 0
        index.error_message = None

        index.embedding_model = (
            settings.embedding_model
        )

    else:

        index = KnowledgeIndex(
            video_id=video_id,
            status="pending",
            progress=0,
            total_chunks=0,
            processed_chunks=0,
            embedding_model=settings.embedding_model
        )

        db.add(index)

    db.commit()
    db.refresh(index)

    background_tasks.add_task(
        index_video,
        video_id
    )

    return index


# -----------------------------------
# 2. Get indexing status
# -----------------------------------

@router.get(
    "/videos/{video_id}/index",
    response_model=IndexResponse
)
def get_index_status(
    video_id: uuid.UUID,
    db: Session = Depends(get_db)
):

    index = db.get(
        KnowledgeIndex,
        video_id
    )

    if index is None:

        raise HTTPException(
            status_code=404,
            detail="Knowledge index not found"
        )

    return index


# -----------------------------------
# 3. View stored transcript chunks
# -----------------------------------

@router.get(
    "/videos/{video_id}/chunks",
    response_model=ChunkListResponse
)
def get_video_chunks(
    video_id: uuid.UUID,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    db: Session = Depends(get_db)
):

    video = db.get(
        Video,
        video_id
    )

    if video is None:

        raise HTTPException(
            status_code=404,
            detail="Video not found"
        )

    index = db.get(
        KnowledgeIndex,
        video_id
    )

    if index is None or index.status != "completed":

        raise HTTPException(
            status_code=409,
            detail="Knowledge index is not ready"
        )

    total = db.scalar(
        select(func.count())
        .select_from(TranscriptChunk)
        .where(
            TranscriptChunk.video_id == video_id
        )
    )

    statement = (
        select(
            TranscriptChunk.id,
            TranscriptChunk.chunk_index,
            TranscriptChunk.text,
            TranscriptChunk.start_ms,
            TranscriptChunk.end_ms,
            TranscriptChunk.token_count
        )
        .where(
            TranscriptChunk.video_id == video_id
        )
        .order_by(
            TranscriptChunk.chunk_index
        )
        .offset(offset)
        .limit(limit)
    )

    rows = db.execute(
        statement
    ).all()

    chunks = []

    for row in rows:

        chunks.append({
            "chunk_id": row.id,
            "chunk_index": row.chunk_index,
            "text": row.text,
            "start_ms": row.start_ms,
            "end_ms": row.end_ms,
            "start_timestamp": format_timestamp(
                row.start_ms
            ),
            "end_timestamp": format_timestamp(
                row.end_ms
            ),
            "token_count": row.token_count,
            "youtube_timestamp_url": timestamp_url(
                video.youtube_video_id,
                row.start_ms
            )
        })

    return {
        "video_id": video_id,
        "total_chunks": total,
        "offset": offset,
        "limit": limit,
        "chunks": chunks
    }


# -----------------------------------
# 4. Perform semantic search
# -----------------------------------

@router.post(
    "/videos/{video_id}/search",
    response_model=SearchResponse
)
def search_video(
    video_id: uuid.UUID,
    request: SearchRequest,
    db: Session = Depends(get_db)
):

    video = db.get(
        Video,
        video_id
    )

    if video is None:

        raise HTTPException(
            status_code=404,
            detail="Video not found"
        )

    index = db.get(
        KnowledgeIndex,
        video_id
    )

    if index is None or index.status != "completed":

        raise HTTPException(
            status_code=409,
            detail="Knowledge index is not ready"
        )

    if index.embedding_model != settings.embedding_model:

        raise HTTPException(
            status_code=409,
            detail="Embedding model changed. Reindex video."
        )

    started_at = time.perf_counter()

    try:

        results = semantic_search(
            db=db,
            video_id=video_id,
            query=request.query,
            top_k=request.top_k
        )

    except EmbeddingError as exc:

        raise HTTPException(
            status_code=503,
            detail="Embedding provider unavailable"
        ) from exc

    for result in results:

        result["youtube_timestamp_url"] = (
            timestamp_url(
                video.youtube_video_id,
                result["start_ms"]
            )
        )

    elapsed_ms = (
        time.perf_counter() - started_at
    ) * 1000

    return {
        "video_id": video_id,
        "query": request.query,
        "top_k": request.top_k,
        "total_results": len(results),
        "retrieval_time_ms": round(
            elapsed_ms,
            2
        ),
        "results": results
    }