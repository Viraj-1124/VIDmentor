def reciprocal_rank_fusion(
    dense_results: list[dict],
    lexical_results: list[dict],
    k: int = 60
) -> list[dict]:

    if k < 1:
        raise ValueError(
            "RRF constant must be positive"
        )

    combined = {}

    # Process both retrieval systems.
    ranked_lists = [
        ("dense", dense_results),
        ("lexical", lexical_results)
    ]

    for method, results in ranked_lists:

        seen = set()

        for rank, item in enumerate(results, start=1):

            chunk_id = str(item["chunk_id"])

            # Prevent duplicate contributions from
            # the same retrieval system.
            if chunk_id in seen:
                continue

            seen.add(chunk_id)

            if chunk_id not in combined:

                combined[chunk_id] = {
                    "chunk_id": item["chunk_id"],
                    "chunk_index": item["chunk_index"],
                    "text": item["text"],
                    "start_ms": item["start_ms"],
                    "end_ms": item["end_ms"],

                    "dense_rank": None,
                    "dense_similarity": None,

                    "lexical_rank": None,
                    "lexical_score": None,

                    "rrf_score": 0.0,
                    "rerank_score": None
                }

            record = combined[chunk_id]

            record["rrf_score"] += (
                1.0 / (k + rank)
            )

            if method == "dense":

                record["dense_rank"] = rank

                similarity = item.get("similarity")

                if similarity is None:

                    distance = item.get("distance")

                    if distance is not None:
                        similarity = 1 - float(distance)

                record["dense_similarity"] = (
                    float(similarity)
                    if similarity is not None
                    else None
                )

            else:

                record["lexical_rank"] = rank

                record["lexical_score"] = float(
                    item["lexical_score"]
                )

    ranked_results = sorted(
        combined.values(),
        key=lambda item: (
            -item["rrf_score"],
            item["chunk_index"],
            str(item["chunk_id"])
        )
    )

    for rank, item in enumerate(
        ranked_results,
        start=1
    ):
        item["rank"] = rank

    return ranked_results