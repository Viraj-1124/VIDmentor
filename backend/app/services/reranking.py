import logging
import threading

from functools import lru_cache

import numpy as np

from app.core.config import settings


logger = logging.getLogger(__name__)

_model_lock = threading.Lock()


class RerankingError(Exception):
    pass


@lru_cache(maxsize=1)
def get_reranker_model():

    try:

        import torch

        from sentence_transformers import CrossEncoder

    except ImportError as exc:

        raise RerankingError(
            "Install sentence-transformers to use reranking"
        ) from exc

    model = CrossEncoder(
        settings.reranker_model,
        device="cpu",
        max_length=512,
        activation_fn=torch.nn.Sigmoid()
    )

    return model


def rerank_results(
    query: str,
    candidates: list[dict]
) -> list[dict]:

    if not candidates:
        return []

    pairs = [
        (query, candidate["text"])
        for candidate in candidates
    ]

    try:

        # Avoid concurrent CPU-heavy model calls.
        with _model_lock:

            model = get_reranker_model()

            scores = model.predict(
                pairs,
                batch_size=settings.reranker_batch_size,
                show_progress_bar=False,
                convert_to_numpy=True
            )

        scores = np.asarray(
            scores,
            dtype=np.float64
        ).reshape(-1)

        if len(scores) != len(candidates):

            raise RerankingError(
                "Reranking score count mismatch"
            )

        if not np.all(np.isfinite(scores)):

            raise RerankingError(
                "Invalid reranking scores"
            )

    except RerankingError:

        raise

    except Exception as exc:

        logger.exception(
            "Cross-encoder reranking failed"
        )

        raise RerankingError(
            "Cross-encoder reranker unavailable"
        ) from exc

    results = []

    for candidate, score in zip(
        candidates,
        scores,
        strict=True
    ):

        item = candidate.copy()

        item["rerank_score"] = float(score)

        results.append(item)

    results.sort(
        key=lambda item: (
            -item["rerank_score"],
            -item["rrf_score"],
            item["chunk_index"]
        )
    )

    for rank, item in enumerate(results, start=1):
        item["rank"] = rank

    return results