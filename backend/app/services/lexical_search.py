import uuid
import string

from sqlalchemy import text
from sqlalchemy.orm import Session


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "what", "which", "who", "why", "how", "when",
    "where", "does", "do", "did", "can", "could",
    "would", "should", "please", "me", "you",
    "and", "or", "of", "in", "on", "at", "to",
    "for", "with", "about", "this", "that",
    "explain", "tell"
}


def build_keyword_query(query: str) -> str:

    terms = []
    seen = set()

    for word in query.split():

        term = word.strip('.,!?;:()[]{}"“”')

        term = term.replace('"', "")

        if not term:
            continue

        if not any(char.isalnum() for char in term):
            continue

        normalized = term.casefold()

        if normalized.strip(string.punctuation) in STOP_WORDS:
            continue

        if normalized in seen:
            continue

        seen.add(normalized)

        terms.append(f'"{term}"')

        # Bound the complexity of the search query.
        if len(terms) >= 24:
            break

    return " OR ".join(terms)


def lexical_search(
    db: Session,
    video_id: uuid.UUID,
    query: str,
    top_k: int = 12
) -> list[dict]:

    keyword_query = build_keyword_query(query)

    if not keyword_query:
        return []

    statement = text("""
        WITH search_query AS (
            SELECT websearch_to_tsquery(
                'simple'::regconfig,
                :keyword_query
            ) AS ts_query
        )
        SELECT
            c.id AS chunk_id,
            c.chunk_index,
            c.text,
            c.start_ms,
            c.end_ms,

            ts_rank_cd(
                to_tsvector(
                    'simple'::regconfig,
                    c.text
                ),
                q.ts_query,
                32
            ) AS lexical_score

        FROM transcript_chunks AS c

        CROSS JOIN search_query AS q

        WHERE c.video_id = :video_id

        AND to_tsvector(
            'simple'::regconfig,
            c.text
        ) @@ q.ts_query

        ORDER BY
            lexical_score DESC,
            c.chunk_index ASC

        LIMIT :top_k
    """)

    rows = db.execute(
        statement,
        {
            "video_id": video_id,
            "keyword_query": keyword_query,
            "top_k": top_k
        }
    ).mappings().all()

    results = []

    for rank, row in enumerate(rows, start=1):

        results.append({
            "rank": rank,
            "chunk_id": row["chunk_id"],
            "chunk_index": row["chunk_index"],
            "text": row["text"],
            "start_ms": row["start_ms"],
            "end_ms": row["end_ms"],
            "lexical_score": float(
                row["lexical_score"]
            )
        })

    return results