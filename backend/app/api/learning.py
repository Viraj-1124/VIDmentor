import uuid

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query
)

from sqlalchemy import select, func, cast, Float
from sqlalchemy.orm import Session

from app.db.session import get_db

from app.models.video import Video

from app.models.learning import (
    LearningArtifact,
    QuizAttempt
)

from app.schemas.learning import (
    LearningRequest,
    LearningResponse,
    LearningKind,
    QuizSubmitRequest,
    QuizAttemptResponse
)

from app.services.learning import (
    generate_learning,
    public_artifact,
    submit_quiz
)

from app.services.learning_context import LearningError

from app.services.deepseek import DeepSeekError


router = APIRouter(
    tags=["Learning Intelligence"]
)


def require_video(
    db: Session,
    video_id: uuid.UUID
):

    if db.get(Video, video_id) is None:

        raise HTTPException(
            status_code=404,
            detail="Video not found"
        )


# -------------------------------------
# 1. Generate learning material
# -------------------------------------

@router.post(
    "/videos/{video_id}/learning",
    response_model=LearningResponse
)
def generate_material(
    video_id: uuid.UUID,
    request: LearningRequest
):

    try:

        return generate_learning(
            video_id,
            request
        )

    except (LearningError, DeepSeekError) as exc:

        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc)
        ) from exc


# -------------------------------------
# 2. List generated learning materials
# -------------------------------------

@router.get(
    "/videos/{video_id}/learning",
    response_model=list[LearningResponse]
)
def list_materials(
    video_id: uuid.UUID,

    kind: LearningKind | None = None,

    offset: int = Query(default=0, ge=0),

    limit: int = Query(default=10, ge=1, le=50),

    db: Session = Depends(get_db)
):

    require_video(
        db,
        video_id
    )

    statement = select(
        LearningArtifact
    ).where(
        LearningArtifact.video_id == video_id
    )

    if kind is not None:

        statement = statement.where(
            LearningArtifact.kind == kind
        )

    artifacts = db.scalars(
        statement.order_by(
            LearningArtifact.created_at.desc(),
            LearningArtifact.id
        )
        .offset(offset)
        .limit(limit)
    ).all()

    return [
        public_artifact(artifact, cached=True)
        for artifact in artifacts
    ]


# -------------------------------------
# 3. Get an existing learning artifact
# -------------------------------------

@router.get(
    "/learning/{artifact_id}",
    response_model=LearningResponse
)
def get_material(
    artifact_id: uuid.UUID,

    db: Session = Depends(get_db)
):

    artifact = db.get(
        LearningArtifact,
        artifact_id
    )

    if artifact is None:

        raise HTTPException(
            status_code=404,
            detail="Learning artifact not found"
        )

    return public_artifact(
        artifact,
        cached=True
    )


# -------------------------------------
# 4. Submit quiz answers
# -------------------------------------

@router.post(
    "/learning/{artifact_id}/attempts",
    response_model=QuizAttemptResponse,
    status_code=201
)
def submit_attempt(
    artifact_id: uuid.UUID,

    request: QuizSubmitRequest,

    db: Session = Depends(get_db)
):

    try:

        return submit_quiz(
            db=db,

            artifact_id=artifact_id,

            answers=request.answers
        )

    except LearningError as exc:

        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc)
        ) from exc


# -------------------------------------
# 5. Retrieve previous quiz attempts
# -------------------------------------

@router.get(
    "/learning/{artifact_id}/attempts",
    response_model=list[QuizAttemptResponse]
)
def list_attempts(
    artifact_id: uuid.UUID,

    offset: int = Query(default=0, ge=0),

    limit: int = Query(default=20, ge=1, le=100),

    db: Session = Depends(get_db)
):

    artifact = db.get(
        LearningArtifact,
        artifact_id
    )

    if artifact is None:

        raise HTTPException(
            status_code=404,
            detail="Learning artifact not found"
        )

    if artifact.kind != "quiz":

        raise HTTPException(
            status_code=422,
            detail="This artifact is not a quiz"
        )

    return db.scalars(
        select(QuizAttempt)
        .where(
            QuizAttempt.artifact_id == artifact_id
        )
        .order_by(
            QuizAttempt.created_at.desc(),
            QuizAttempt.id
        )
        .offset(offset)
        .limit(limit)
    ).all()


# -------------------------------------
# 6. Learning analytics
# -------------------------------------

@router.get(
    "/videos/{video_id}/learning/stats"
)
def learning_stats(
    video_id: uuid.UUID,

    db: Session = Depends(get_db)
):

    require_video(
        db,
        video_id
    )

    rows = db.execute(
        select(
            LearningArtifact.kind,

            func.count(LearningArtifact.id)
        )
        .where(
            LearningArtifact.video_id == video_id
        )
        .group_by(
            LearningArtifact.kind
        )
    ).all()

    counts = {
        "summary": 0,
        "quiz": 0,
        "flashcards": 0
    }

    for kind, count in rows:

        counts[kind] = count

    attempts, average, best = db.execute(
        select(
            func.count(QuizAttempt.id),

            func.avg(
                cast(QuizAttempt.score, Float)
                / QuizAttempt.total * 100
            ),

            func.max(
                cast(QuizAttempt.score, Float)
                / QuizAttempt.total * 100
            )
        )
        .join(
            LearningArtifact,

            LearningArtifact.id
            == QuizAttempt.artifact_id
        )
        .where(
            LearningArtifact.video_id == video_id
        )
    ).one()

    return {
        "video_id": video_id,

        "generated_materials": counts,

        "quiz_attempts": attempts,

        "average_quiz_score": (
            round(float(average), 2)
            if average is not None
            else None
        ),

        "best_quiz_score": (
            round(float(best), 2)
            if best is not None
            else None
        )
    }