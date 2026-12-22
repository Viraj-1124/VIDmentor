from dataclasses import dataclass

import tiktoken


encoder = tiktoken.get_encoding("cl100k_base")


@dataclass
class ChunkData:

    chunk_index: int
    text: str
    start_ms: int
    end_ms: int
    token_count: int


def count_tokens(text: str) -> int:

    return len(
        encoder.encode(
            text,
            disallowed_special=()
        )
    )


def split_large_segment(
    segment: dict,
    max_tokens: int
) -> list[dict]:

    text = segment["text"].strip()

    if not text:
        return []

    if count_tokens(text) <= max_tokens:
        return [segment]

    # Split oversized segments without corrupting Unicode.
    # Preserve original timestamps because finer timing
    # information is not available.

    pieces = []
    remaining = text

    while remaining:

        if count_tokens(remaining) <= max_tokens:
            pieces.append({
                "text": remaining,
                "start_ms": segment["start_ms"],
                "end_ms": segment["end_ms"]
            })
            break

        low = 1
        high = len(remaining)
        best = 0

        while low <= high:

            mid = (low + high) // 2

            if count_tokens(remaining[:mid]) <= max_tokens:
                best = mid
                low = mid + 1

            else:
                high = mid - 1

        if best == 0:
            raise ValueError(
                "Unable to split oversized transcript segment"
            )

        piece = remaining[:best]

        # Prefer splitting at a whitespace boundary.
        boundary = piece.rfind(" ")

        if boundary > best // 2:
            best = boundary + 1
            piece = remaining[:best]

        if piece.strip():
            pieces.append({
                "text": piece.strip(),
                "start_ms": segment["start_ms"],
                "end_ms": segment["end_ms"]
            })

        remaining = remaining[best:].lstrip()

    return pieces


def create_chunks(
    segments: list[dict],
    chunk_size: int = 400,
    chunk_overlap: int = 80
) -> list[ChunkData]:

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Invalid chunk overlap")

    prepared_segments = []

    # Step 1: Normalize and validate segments.

    for segment in segments:

        text = segment["text"].strip()

        if not text:
            continue

        start_ms = int(segment["start_ms"])
        end_ms = int(segment["end_ms"])

        if start_ms < 0 or end_ms < start_ms:
            raise ValueError("Invalid segment timestamps")

        normalized = {
            "text": text,
            "start_ms": start_ms,
            "end_ms": end_ms
        }

        prepared_segments.extend(
            split_large_segment(
                normalized,
                chunk_size
            )
        )

    prepared_segments.sort(
        key=lambda segment: segment["start_ms"]
    )

    if not prepared_segments:
        return []

    chunks = []

    start = 0
    n = len(prepared_segments)

    # Step 2: Construct overlapping chunks.

    while start < n:

        end = start
        chunk_segments = []
        current_text = ""

        while end < n:

            segment = prepared_segments[end]

            candidate_text = " ".join(
                filter(
                    None,
                    [current_text, segment["text"]]
                )
            )

            if count_tokens(candidate_text) > chunk_size:
                break

            chunk_segments.append(segment)
            current_text = candidate_text

            end += 1

        if not chunk_segments:
            raise ValueError("Unable to create transcript chunk")

        # Step 3: Save chunk metadata.

        chunks.append(
            ChunkData(
                chunk_index=len(chunks),
                text=current_text,
                start_ms=chunk_segments[0]["start_ms"],
                end_ms=max(
                    s["end_ms"]
                    for s in chunk_segments
                ),
                token_count=count_tokens(current_text)
            )
        )

        if end == n:
            break

        # Step 4: Calculate overlap using whole segments.

        next_start = end
        overlap_segments = []

        while next_start > start + 1:

            previous_segment = prepared_segments[
                next_start - 1
            ]

            candidate_overlap = [
                previous_segment["text"],
                *overlap_segments
            ]

            overlap_text = " ".join(candidate_overlap)

            if count_tokens(overlap_text) > chunk_overlap:
                break

            overlap_segments = candidate_overlap

            next_start -= 1

        # Ensure the next chunk can include new content.
        # Otherwise remove overlap until new content fits.

        while next_start < end:

            candidate_text = " ".join(
                segment["text"]
                for segment in prepared_segments[
                    next_start:end + 1
                ]
            )

            if count_tokens(candidate_text) <= chunk_size:
                break

            next_start += 1

        # Guarantee forward progress.

        start = max(start + 1, next_start)

    return chunks