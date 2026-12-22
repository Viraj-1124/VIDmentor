import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.chunks import TranscriptChunk
from app.services.embeddings import EmbeddingService

def format_timestamp(milliseconds: int) -> str:
    total_seconds = milliseconds // 1000
    hours,remaining = divmod(
        total_seconds,
        3600
    )
    minutes, seconds = divmod(
        remaining,
        60
    )

    if hours > 0:
        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{seconds:02d}"
        )
    return f"{minutes:02d}:{seconds:02d}"

def semantic_search(
        db: Session,
        video_id: uuid.UUID,
        query: str,
        top_k: int =5
) -> list[dict]:
    #step 1: Generate query embedding.
    service = EmbeddingService()
    try:
        query_embedding = service.embed_query(
            query
        )
    finally:
        service.close()

    #step 2:Calculate cosine distance in PostgreSQL
    distance = (
        TranscriptChunk.embedding.cosine_distance(
            query_embedding
        )
    )

    statement = (
        select(
            TranscriptChunk.id,
            TranscriptChunk.chunk_index,
            TranscriptChunk.text,
            TranscriptChunk.start_ms,
            TranscriptChunk.end_ms,
            TranscriptChunk.token_count,
            distance.label("distance")
    )
    .where(
            TranscriptChunk.video_id == video_id,
            TranscriptChunk.embedding_model
            == settings.embedding_model
        )
        .order_by(
            distance.asc(),
            TranscriptChunk.chunk_index.asc()
        )
        .limit(top_k)
    )
    rows = db.execute(
        statement
    ).all()

    #step 3: Prepare retrieval response
    results = []
    for rank, row in enumerate(rows, start=1):
        similarity = 1 - float(row.distance)

        # Guard against tiny floating-point deviations.

        similarity = max(
            -1.0,
            min(1.0, similarity)
        )

        results.append({
            "rank": rank,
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
            "similarity": round(similarity, 6)
        })

    return results