import logging
import uuid

from sqlalchemy import select, delete

from app.core.config import settings
from app.db.session import SessionLocal

from app.models.transcript import Transcript
from app.models.chunks import TranscriptChunk
from app.models.knowledge_index import KnowledgeIndex

from app.services.chunking import create_chunks
from app.services.embeddings import EmbeddingService


logger = logging.getLogger(__name__)


def index_video(video_id: uuid.UUID) -> None:

    db = SessionLocal()

    embedding_service = None

    try:

        # Step 1: Claim the pending indexing job.

        index = db.execute(
            select(KnowledgeIndex)
            .where(
                KnowledgeIndex.video_id == video_id
            )
            .with_for_update()
        ).scalar_one_or_none()

        if index is None:
            return

        if index.status != "pending":
            return

        index.status = "chunking"
        index.progress = 10
        index.error_message = None

        db.commit()

        # Step 2: Fetch existing transcript.

        transcript = db.execute(
            select(Transcript).where(
                Transcript.video_id == video_id
            )
        ).scalar_one_or_none()

        if transcript is None:
            raise ValueError("Transcript not found")

        segments = transcript.segments

        if not segments:
            raise ValueError(
                "Timestamped transcript segments are empty"
            )

        # Step 3: Create timestamp-aware chunks.

        chunks = create_chunks(
            segments=segments,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )

        if not chunks:
            raise ValueError(
                "No valid transcript chunks generated"
            )

        index.status = "embedding"
        index.progress = 20
        index.total_chunks = len(chunks)
        index.processed_chunks = 0

        db.commit()

        # Step 4: Generate embeddings in batches.

        embedding_service = EmbeddingService()

        all_embeddings = []

        batch_size = settings.embedding_batch_size

        total_chunks = len(chunks)

        for start in range(
            0,
            total_chunks,
            batch_size
        ):

            batch = chunks[
                start:start + batch_size
            ]

            texts = [
                chunk.text
                for chunk in batch
            ]

            embeddings = (
                embedding_service.embed_documents(
                    texts
                )
            )

            all_embeddings.extend(embeddings)

            processed = len(all_embeddings)

            index.processed_chunks = processed

            index.progress = 20 + int(
                65 * processed / total_chunks
            )

            db.commit()

        if len(all_embeddings) != total_chunks:
            raise ValueError(
                "Chunk and embedding count mismatch"
            )

        # Step 5: Begin storing the completed index.

        index.status = "storing"
        index.progress = 90

        db.commit()

        # Step 6: Replace old chunks atomically.
        # Existing chunks remain intact if this
        # transaction fails.

        db.execute(
            delete(TranscriptChunk).where(
                TranscriptChunk.video_id == video_id
            )
        )

        records = []

        for chunk, embedding in zip(
            chunks,
            all_embeddings,
            strict=True
        ):

            record = TranscriptChunk(
                video_id=video_id,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                start_ms=chunk.start_ms,
                end_ms=chunk.end_ms,
                token_count=chunk.token_count,
                embedding_model=settings.embedding_model,
                embedding=embedding
            )

            records.append(record)

        db.add_all(records)

        # Step 7: Mark knowledge indexing completed.

        index.status = "completed"
        index.progress = 100
        index.total_chunks = total_chunks
        index.processed_chunks = total_chunks
        index.embedding_model = (
            settings.embedding_model
        )
        index.error_message = None

        db.commit()

        logger.info(
            "Indexed video %s with %s chunks",
            video_id,
            total_chunks
        )

    except Exception:

        db.rollback()

        logger.exception(
            "Knowledge indexing failed for video %s",
            video_id
        )

        index = db.get(
            KnowledgeIndex,
            video_id
        )

        if index is not None:

            index.status = "failed"

            index.error_message = (
                "Knowledge indexing failed. "
                "Check server logs for details."
            )

            db.commit()

    finally:

        try:

            if embedding_service is not None:
                embedding_service.close()

        finally:

            db.close()