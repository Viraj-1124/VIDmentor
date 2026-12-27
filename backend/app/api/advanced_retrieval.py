import uuid

from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from sqlalchemy.orm import Session

from app.core.config import settings

from app.db.session import get_db

from app.models.video import Video

from app.models.knowledge_index import KnowledgeIndex

from app.schemas.retrieval import (
    RetrievalRequest,
    RetrievalResponse
)

from app.services.advanced_retrieval import retrieve

from app.services.embeddings import EmbeddingError

from app.services.reranking import RerankingError


router = APIRouter(
    tags=["Advanced Retrieval"]
)


@router.post(
    "/videos/{video_id}/retrieve",
    response_model=RetrievalResponse
)
def retrieve_video(
    video_id: uuid.UUID,
    request: RetrievalRequest,
    db: Session = Depends(get_db)
):

    # 1. Validate video.

    video = db.get(
        Video,
        video_id
    )

    if video is None:

        raise HTTPException(
            status_code=404,
            detail="Video not found"
        )

    # 2. Validate knowledge index.

    index = db.get(
        KnowledgeIndex,
        video_id
    )

    if index is None or index.status != "completed":

        raise HTTPException(
            status_code=409,
            detail="Knowledge index is not ready"
        )

    # Lexical-only search does not need
    # a compatible embedding provider.

    if (
        request.method != "lexical"
        and index.embedding_model
        != settings.embedding_model
    ):

        raise HTTPException(
            status_code=409,
            detail=(
                "Embedding model changed. "
                "Reindex video."
            )
        )

    # 3. Call our advanced retrieval pipeline.

    try:

        return retrieve(
            db=db,
            video_id=video_id,
            youtube_video_id=video.youtube_video_id,
            query=request.query,
            method=request.method,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            max_context_tokens=request.max_context_tokens,
            overlap_threshold=request.overlap_threshold
        )

    except EmbeddingError as exc:

        raise HTTPException(
            status_code=503,
            detail="Embedding provider unavailable"
        ) from exc

    except RerankingError as exc:

        raise HTTPException(
            status_code=503,
            detail="Reranking model unavailable"
        ) from exc