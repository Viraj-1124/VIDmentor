import uuid

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from pydantic import ValidationError

from app.core.config import settings
from app.db.session import SessionLocal

from app.models.learning import (
    LearningArtifact,
    QuizAttempt
)

from app.schemas.learning import (
    LearningRequest,
    LearningResponse,
    MapNotes,
    SummaryContent,
    QuizContent,
    FlashcardContent
)

from app.services.deepseek import DeepSeekService

from app.services.learning_context import (
    LearningError,
    load_learning_sources,
    evidence_record,
    create_batches,
    build_cache_key
)

from app.services.learning_prompts import (
    build_map_messages,
    build_learning_messages
)


PROMPT_VERSION = "learning-v1"

CONTENT_MODELS = {
    "summary": SummaryContent,
    "quiz": QuizContent,
    "flashcards": FlashcardContent
}


def verify_sources(
    items,
    allowed_ids: set[str]
):

    for item in items:

        if not set(item.source_ids).issubset(
            allowed_ids
        ):

            raise LearningError(
                502,
                "AI generated invalid source references"
            )


def validate_learning_content(
    data: dict,
    request: LearningRequest,
    allowed_ids: set[str]
):

    model = CONTENT_MODELS[request.kind]

    try:

        content = model.model_validate(data)

    except ValidationError as exc:

        raise LearningError(
            502,
            "AI returned invalid learning material"
        ) from exc

    if len(content.items) != request.count:

        raise LearningError(
            502,
            "AI returned an incorrect number of items"
        )

    key_field = {
        "summary": "heading",
        "quiz": "question",
        "flashcards": "front"
    }[request.kind]

    unique_items = {
        " ".join(
            getattr(item, key_field).casefold().split()
        )
        for item in content.items
    }

    if len(unique_items) != len(content.items):

        raise LearningError(
            502,
            "AI returned duplicate learning items"
        )

    verify_sources(
        content.items,
        allowed_ids
    )

    return content


def usage_record(
    completion,
    operation: str
) -> dict:

    return {
        "operation": operation,

        "model": completion.model,

        "usage": completion.usage,

        "latency_ms": completion.latency_ms
    }


def calculate_total_tokens(
    usage: list[dict]
) -> int | None:

    if any(
        "total_tokens" not in call["usage"]
        for call in usage
    ):

        return None

    return sum(
        call["usage"]["total_tokens"]
        for call in usage
    )


def public_artifact(
    artifact: LearningArtifact,
    cached: bool = False
) -> LearningResponse:

    content = artifact.content

    sources = artifact.sources

    # Do not reveal quiz answers before submission.

    if artifact.kind == "quiz":

        content = {
            "title": artifact.content["title"],

            "items": [
                {
                    "number": number,

                    "question": item["question"],

                    "options": item["options"]
                }
                for number, item in enumerate(
                    artifact.content["items"],
                    start=1
                )
            ]
        }

        sources = []

    return LearningResponse(
        id=artifact.id,

        video_id=artifact.video_id,

        kind=artifact.kind,

        configuration=artifact.configuration,

        content=content,

        sources=sources,

        usage=artifact.usage,

        total_tokens=calculate_total_tokens(
            artifact.usage
        ),

        created_at=artifact.created_at,

        cached=cached
    )


def generate_learning(
    video_id: uuid.UUID,
    request: LearningRequest
) -> LearningResponse:

    # --------------------------------------
    # 1. Load transcript evidence
    # --------------------------------------

    sources = load_learning_sources(
        video_id,
        request
    )

    generation_config = {
        "model": settings.deepseek_model,

        "prompt_version": PROMPT_VERSION,

        "batch_tokens": (
            settings.learning_batch_tokens
        ),

        "max_batches": (
            settings.learning_max_batches
        ),

        "map_max_tokens": (
            settings.learning_map_max_tokens
        ),

        "output_max_tokens": (
            settings.learning_output_max_tokens
        )
    }

    cache_key = build_cache_key(
        video_id,
        request,
        sources,
        generation_config
    )

    # --------------------------------------
    # 2. Check database cache
    # --------------------------------------

    with SessionLocal() as db:

        cached = db.scalar(
            select(LearningArtifact).where(
                LearningArtifact.cache_key
                == cache_key
            )
        )

        if cached is not None:

            return public_artifact(
                cached,
                cached=True
            )

    # --------------------------------------
    # 3. Create token-aware batches
    # --------------------------------------

    batches = create_batches(
        sources=sources,

        token_limit=(
            settings.learning_batch_tokens
        ),

        max_batches=(
            settings.learning_max_batches
        )
    )

    llm = DeepSeekService()

    usage = []

    # --------------------------------------
    # 4. Extract notes for long videos
    # --------------------------------------

    if len(batches) == 1:

        evidence = [
            evidence_record(source)
            for source in batches[0]
        ]

        evidence_type = "transcript_passages"

        allowed_ids = {
            source["source_id"]
            for source in sources
        }

    else:

        notes = []

        for number, batch in enumerate(
            batches,
            start=1
        ):

            completion = llm.complete_json(
                messages=build_map_messages(batch),

                max_tokens=(
                    settings.learning_map_max_tokens
                )
            )

            usage.append(
                usage_record(
                    completion,
                    f"map_batch_{number}"
                )
            )

            try:

                batch_notes = (
                    MapNotes.model_validate(
                        completion.data
                    )
                )

            except ValidationError as exc:

                raise LearningError(
                    502,
                    "AI returned invalid batch notes"
                ) from exc

            batch_ids = {
                source["source_id"]
                for source in batch
            }

            verify_sources(
                batch_notes.notes,
                batch_ids
            )

            notes.extend([
                note.model_dump(mode="json")
                for note in batch_notes.notes
            ])

        evidence = notes

        evidence_type = "extracted_notes"

        allowed_ids = {
            source_id
            for note in notes
            for source_id in note["source_ids"]
        }

    # --------------------------------------
    # 5. Generate final learning material
    # --------------------------------------

    completion = llm.complete_json(
        messages=build_learning_messages(
            request=request,

            evidence=evidence,

            evidence_type=evidence_type
        ),

        max_tokens=(
            settings.learning_output_max_tokens
        )
    )

    usage.append(
        usage_record(
            completion,
            "generate_" + request.kind
        )
    )

    # --------------------------------------
    # 6. Validate generated content
    # --------------------------------------

    content = validate_learning_content(
        data=completion.data,

        request=request,

        allowed_ids=allowed_ids
    )

    used_ids = {
        source_id
        for item in content.items
        for source_id in item.source_ids
    }

    citations = []

    for source in sources:

        if source["source_id"] not in used_ids:

            continue

        citation = {
            key: value

            for key, value in source.items()

            if key != "text"
        }

        citation["excerpt"] = (
            source["text"][:500]
        )

        citations.append(citation)

    configuration = {
        **request.model_dump(mode="json"),

        **generation_config,

        "batch_count": len(batches),

        "source_count": len(sources)
    }

    # --------------------------------------
    # 7. Persist the validated artifact
    # --------------------------------------

    with SessionLocal() as db:

        artifact = LearningArtifact(
            video_id=video_id,

            kind=request.kind,

            cache_key=cache_key,

            configuration=configuration,

            content=content.model_dump(
                mode="json"
            ),

            sources=citations,

            usage=usage
        )

        db.add(artifact)

        try:

            db.commit()

        except IntegrityError:

            db.rollback()

            # Another request may have generated
            # the same artifact concurrently.

            cached = db.scalar(
                select(LearningArtifact).where(
                    LearningArtifact.cache_key
                    == cache_key
                )
            )

            if cached is not None:

                return public_artifact(
                    cached,
                    cached=True
                )

            raise

        db.refresh(artifact)

        return public_artifact(artifact)


# --------------------------------------
# Quiz evaluation
# --------------------------------------

def grade_quiz(
    content: dict,
    answers: list[int | None],
    sources: list[dict]
) -> dict:

    questions = content["items"]

    if len(answers) != len(questions):

        raise LearningError(
            422,
            "Submit one answer per quiz question"
        )

    source_map = {
        source["source_id"]: source
        for source in sources
    }

    score = 0

    results = []

    for number, (question, selected) in enumerate(
        zip(questions, answers, strict=True),
        start=1
    ):

        correct_index = question["correct_index"]

        is_correct = (
            selected is not None
            and selected == correct_index
        )

        if is_correct:

            score += 1

        results.append({
            "number": number,

            "question": question["question"],

            "selected_index": selected,

            "correct_index": correct_index,

            "is_correct": is_correct,

            "explanation": question["explanation"],

            "citations": [
                source_map[source_id]

                for source_id in question["source_ids"]
            ]
        })

    total = len(questions)

    return {
        "score": score,

        "total": total,

        "percentage": round(
            score / total * 100,
            2
        ),

        "questions": results
    }


def submit_quiz(
    db: Session,
    artifact_id: uuid.UUID,
    answers: list[int | None]
) -> QuizAttempt:

    artifact = db.get(
        LearningArtifact,
        artifact_id
    )

    if artifact is None:

        raise LearningError(
            404,
            "Learning artifact not found"
        )

    if artifact.kind != "quiz":

        raise LearningError(
            422,
            "This artifact is not a quiz"
        )

    result = grade_quiz(
        content=artifact.content,

        answers=answers,

        sources=artifact.sources
    )

    attempt = QuizAttempt(
        artifact_id=artifact_id,

        answers=answers,

        score=result["score"],

        total=result["total"],

        result=result
    )

    db.add(attempt)

    db.commit()

    db.refresh(attempt)

    return attempt