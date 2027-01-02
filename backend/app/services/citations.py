import re

from app.schemas.chat import Citation


ABSTENTION_MESSAGE = (
    "I couldn't find enough reliable information "
    "in the retrieved parts of this video "
    "to answer that question."
)


def build_sources(
    context_chunks: list[dict]
) -> list[dict]:

    sources = []

    for number, chunk in enumerate(
        context_chunks,
        start=1
    ):

        source = chunk.copy()

        source["source_id"] = f"S{number}"

        sources.append(source)

    return sources


def validate_answer(
    generated: dict,
    sources: list[dict]
) -> tuple[
    bool,
    str,
    list[Citation],
    str | None
]:

    answerable = generated.get("answerable")

    answer = generated.get("answer")

    if answerable is False:

        return (
            False,
            ABSTENTION_MESSAGE,
            [],
            "insufficient_context"
        )

    if (
        answerable is not True
        or not isinstance(answer, str)
        or not answer.strip()
    ):

        return (
            False,
            ABSTENTION_MESSAGE,
            [],
            "invalid_output"
        )

    answer = answer.strip()

    # Find citation-like placeholders.

    citation_tags = re.findall(
        r"\[S[^\]\r\n]*\]",
        answer
    )

    if not citation_tags:

        return (
            False,
            ABSTENTION_MESSAGE,
            [],
            "invalid_citations"
        )

    available_sources = {
        source["source_id"]: source
        for source in sources
    }

    citations = []

    seen = set()

    for tag in citation_tags:

        source_id = tag[1:-1]

        if source_id not in available_sources:

            return (
                False,
                ABSTENTION_MESSAGE,
                [],
                "invalid_citations"
            )

        if source_id in seen:

            continue

        seen.add(source_id)

        source = available_sources[source_id]

        citations.append(
            Citation(
                source_id=source_id,

                chunk_id=source["chunk_id"],

                chunk_index=source["chunk_index"],

                start_ms=source["start_ms"],

                end_ms=source["end_ms"],

                start_timestamp=source[
                    "start_timestamp"
                ],

                end_timestamp=source[
                    "end_timestamp"
                ],

                youtube_timestamp_url=source[
                    "youtube_timestamp_url"
                ],

                excerpt=source["text"][:500]
            )
        )

    return (
        True,
        answer,
        citations,
        None
    )