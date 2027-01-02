import json
import uuid
import hashlib

from sqlalchemy import select

from app.db.session import SessionLocal

from app.models.video import Video
from app.models.chunks import TranscriptChunk
from app.models.knowledge_index import KnowledgeIndex

from app.services.chunking import count_tokens
from app.services.retrieval import format_timestamp

from app.schemas.learning import LearningRequest


class LearningError(Exception):

    def __init__(
        self,
        status_code: int,
        message: str
    ):

        super().__init__(message)

        self.status_code = status_code


def load_learning_sources(
    video_id: uuid.UUID,
    request: LearningRequest
) -> list[dict]:

    with SessionLocal() as db:

        video = db.get(Video, video_id)

        if video is None:

            raise LearningError(
                404,
                "Video not found"
            )

        index = db.get(
            KnowledgeIndex,
            video_id
        )

        if index is None or index.status != "completed":

            raise LearningError(
                409,
                "Knowledge index is not ready"
            )

        statement = (
            select(
                TranscriptChunk.id,
                TranscriptChunk.chunk_index,
                TranscriptChunk.text,
                TranscriptChunk.start_ms,
                TranscriptChunk.end_ms
            )
            .where(
                TranscriptChunk.video_id == video_id
            )
            .order_by(
                TranscriptChunk.chunk_index.asc()
            )
        )

        if request.start_ms is not None:

            statement = statement.where(
                TranscriptChunk.end_ms
                > request.start_ms,

                TranscriptChunk.start_ms
                < request.end_ms
            )

        rows = db.execute(statement).all()

        sources = []

        for row in rows:

            if not row.text.strip():
                continue

            sources.append({
                "source_id": f"S{len(sources) + 1}",

                "chunk_id": str(row.id),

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

                "youtube_timestamp_url": (
                    "https://www.youtube.com/watch"
                    f"?v={video.youtube_video_id}"
                    f"&t={row.start_ms // 1000}s"
                )
            })

    if not sources:

        raise LearningError(
            422,
            "No transcript chunks found in this range"
        )

    return sources


def evidence_record(source: dict) -> dict:

    return {
        "source_id": source["source_id"],

        "start_timestamp": source[
            "start_timestamp"
        ],

        "end_timestamp": source[
            "end_timestamp"
        ],

        "text": source["text"]
    }


def create_batches(
    sources: list[dict],
    token_limit: int,
    max_batches: int
) -> list[list[dict]]:

    batches = []

    current_batch = []

    current_tokens = 0

    for source in sources:

        record = evidence_record(source)

        tokens = count_tokens(
            json.dumps(
                record,
                ensure_ascii=False
            )
        ) + 8

        if tokens > token_limit:

            raise LearningError(
                413,
                "A transcript chunk exceeds the batch limit"
            )

        if (
            current_batch
            and current_tokens + tokens > token_limit
        ):

            batches.append(current_batch)

            current_batch = []

            current_tokens = 0

        current_batch.append(source)

        current_tokens += tokens

    if current_batch:

        batches.append(current_batch)

    if len(batches) > max_batches:

        raise LearningError(
            413,
            f"Video requires {len(batches)} batches. "
            f"The configured limit is {max_batches}. "
            "Select a smaller time range."
        )

    return batches


def build_cache_key(
    video_id: uuid.UUID,
    request: LearningRequest,
    sources: list[dict],
    generation_config: dict
) -> str:

    payload = {
        "video_id": str(video_id),

        "request": request.model_dump(
            mode="json"
        ),

        "sources": sources,

        "generation_config": generation_config
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()