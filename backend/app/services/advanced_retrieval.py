import time
import uuid

from sqlalchemy.orm import Session

from app.core.config import settings

from app.services.retrieval import (
    semantic_search,
    format_timestamp
)

from app.services.lexical_search import lexical_search

from app.services.fusion import reciprocal_rank_fusion

from app.services.reranking import rerank_results

from app.services.context_selection import select_context


def retrieve(
    db: Session,
    video_id: uuid.UUID,
    youtube_video_id: str,
    query: str,
    method: str = "hybrid",
    top_k: int = 5,
    candidate_k: int = 12,
    max_context_tokens: int = 1500,
    overlap_threshold: float = 0.65
) -> dict:

    if method not in {
        "dense",
        "lexical",
        "hybrid",
        "reranked"
    }:
        raise ValueError("Invalid retrieval method")

    started_at = time.perf_counter()

    timings = {}

    dense_results = []

    lexical_results = []

    # ---------------------------------------
    # 1. Dense vector retrieval
    # ---------------------------------------

    if method in {"dense", "hybrid", "reranked"}:

        start = time.perf_counter()

        dense_results = semantic_search(
            db=db,
            video_id=video_id,
            query=query,
            top_k=candidate_k
        )

        timings["dense"] = round(
            (time.perf_counter() - start) * 1000,
            2
        )

    # ---------------------------------------
    # 2. PostgreSQL lexical retrieval
    # ---------------------------------------

    if method in {"lexical", "hybrid", "reranked"}:

        start = time.perf_counter()

        lexical_results = lexical_search(
            db=db,
            video_id=video_id,
            query=query,
            top_k=candidate_k
        )

        timings["lexical"] = round(
            (time.perf_counter() - start) * 1000,
            2
        )

    # ---------------------------------------
    # 3. Reciprocal Rank Fusion
    # ---------------------------------------

    start = time.perf_counter()

    ranked = reciprocal_rank_fusion(
        dense_results=dense_results,
        lexical_results=lexical_results,
        k=settings.rrf_k
    )

    # Bound the number of candidates that
    # will be sent to the cross-encoder.
    ranked = ranked[:candidate_k]

    timings["fusion"] = round(
        (time.perf_counter() - start) * 1000,
        2
    )

    # ---------------------------------------
    # 4. Optional cross-encoder reranking
    # ---------------------------------------

    if method == "reranked" and ranked:

        start = time.perf_counter()

        ranked = rerank_results(
            query=query,
            candidates=ranked
        )

        timings["reranking"] = round(
            (time.perf_counter() - start) * 1000,
            2
        )

    # ---------------------------------------
    # 5. Add timestamp metadata
    # ---------------------------------------

    enriched_results = []

    for rank, item in enumerate(ranked, start=1):

        result = item.copy()

        result["rank"] = rank

        result["start_timestamp"] = (
            format_timestamp(
                result["start_ms"]
            )
        )

        result["end_timestamp"] = (
            format_timestamp(
                result["end_ms"]
            )
        )

        seconds = result["start_ms"] // 1000

        result["youtube_timestamp_url"] = (
            "https://www.youtube.com/watch"
            f"?v={youtube_video_id}&t={seconds}s"
        )

        enriched_results.append(result)

    # ---------------------------------------
    # 6. Optimize final context
    # ---------------------------------------

    start = time.perf_counter()

    context_chunks, context_token_count = (
        select_context(
            ranked_results=enriched_results,
            max_chunks=top_k,
            max_tokens=max_context_tokens,
            overlap_threshold=overlap_threshold
        )
    )

    timings["context_selection"] = round(
        (time.perf_counter() - start) * 1000,
        2
    )

    results = enriched_results[:top_k]

    retrieval_time_ms = round(
        (time.perf_counter() - started_at) * 1000,
        2
    )

    return {
        "video_id": video_id,
        "query": query,
        "method": method,
        "top_k": top_k,
        "candidate_k": candidate_k,

        "dense_candidates": len(dense_results),

        "lexical_candidates": len(lexical_results),

        "fused_candidates": len(ranked),

        "total_results": len(results),

        "retrieval_time_ms": retrieval_time_ms,

        "timings_ms": timings,

        "results": results,

        "context_chunks": context_chunks,

        "context_token_count": context_token_count
    }