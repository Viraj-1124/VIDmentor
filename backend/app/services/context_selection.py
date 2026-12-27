from app.services.chunking import count_tokens


def timestamp_overlap_ratio(
    first: dict,
    second: dict
) -> float:

    overlap_start = max(
        first["start_ms"],
        second["start_ms"]
    )

    overlap_end = min(
        first["end_ms"],
        second["end_ms"]
    )

    overlap_duration = max(
        0,
        overlap_end - overlap_start
    )

    first_duration = (
        first["end_ms"] - first["start_ms"]
    )

    second_duration = (
        second["end_ms"] - second["start_ms"]
    )

    minimum_duration = min(
        first_duration,
        second_duration
    )

    if minimum_duration <= 0:
        return 0.0

    return overlap_duration / minimum_duration


def normalize_text(text: str) -> str:

    return " ".join(
        text.casefold().split()
    )


def is_redundant(
    candidate: dict,
    selected: list[dict],
    overlap_threshold: float = 0.65
) -> bool:

    candidate_text = normalize_text(
        candidate["text"]
    )

    for existing in selected:

        existing_text = normalize_text(
            existing["text"]
        )

        # Exact text duplicate.
        if candidate_text == existing_text:
            return True

        # Strong temporal overlap.
        if timestamp_overlap_ratio(
            candidate,
            existing
        ) >= overlap_threshold:

            return True

    return False


def select_context(
    ranked_results: list[dict],
    max_chunks: int = 5,
    max_tokens: int = 1500,
    overlap_threshold: float = 0.65
) -> tuple[list[dict], int]:

    selected = []

    used_tokens = 0

    for candidate in ranked_results:

        if len(selected) >= max_chunks:
            break

        if is_redundant(
            candidate,
            selected,
            overlap_threshold
        ):
            continue

        token_count = count_tokens(
            candidate["text"]
        )

        if token_count == 0:
            continue

        if used_tokens + token_count > max_tokens:
            continue

        selected.append(candidate)

        used_tokens += token_count

    return selected, used_tokens