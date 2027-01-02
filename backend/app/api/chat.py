import json
import logging
import uuid

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query
)

from fastapi.encoders import jsonable_encoder

from fastapi.responses import StreamingResponse

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.session import get_db

from app.models.video import Video

from app.models.chat import (
    ChatConversation,
    ChatMessage
)

from app.schemas.chat import (
    ConversationCreate,
    ConversationResponse,
    MessageResponse,
    AskRequest,
    AskResponse
)

from app.services.rag import (
    ask_events,
    ChatError
)

from app.services.deepseek import DeepSeekError

from app.services.embeddings import EmbeddingError

from app.services.reranking import RerankingError


logger = logging.getLogger(__name__)

router = APIRouter(
    tags=["Chat"]
)


# -------------------------------------
# 1. Create conversation
# -------------------------------------

@router.post(
    "/videos/{video_id}/conversations",
    response_model=ConversationResponse,
    status_code=201
)
def create_conversation(
    video_id: uuid.UUID,
    request: ConversationCreate,
    db: Session = Depends(get_db)
):

    video = db.get(
        Video,
        video_id
    )

    if video is None:

        raise HTTPException(
            status_code=404,
            detail="Video not found"
        )

    conversation = ChatConversation(
        video_id=video_id,
        title=request.title,
        revision=0
    )

    db.add(conversation)

    db.commit()

    db.refresh(conversation)

    return conversation


# -------------------------------------
# 2. List conversations for a video
# -------------------------------------

@router.get(
    "/videos/{video_id}/conversations",
    response_model=list[ConversationResponse]
)
def list_conversations(
    video_id: uuid.UUID,

    offset: int = Query(
        default=0,
        ge=0
    ),

    limit: int = Query(
        default=20,
        ge=1,
        le=100
    ),

    db: Session = Depends(get_db)
):

    if db.get(Video, video_id) is None:

        raise HTTPException(
            status_code=404,
            detail="Video not found"
        )

    return db.scalars(
        select(ChatConversation)
        .where(
            ChatConversation.video_id
            == video_id
        )
        .order_by(
            ChatConversation.updated_at.desc(),
            ChatConversation.id
        )
        .offset(offset)
        .limit(limit)
    ).all()


# -------------------------------------
# 3. Get conversation messages
# -------------------------------------

@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=list[MessageResponse]
)
def get_messages(
    conversation_id: uuid.UUID,

    offset: int = Query(
        default=0,
        ge=0
    ),

    limit: int = Query(
        default=50,
        ge=1,
        le=100
    ),

    db: Session = Depends(get_db)
):

    conversation = db.get(
        ChatConversation,
        conversation_id
    )

    if conversation is None:

        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    return db.scalars(
        select(ChatMessage)
        .where(
            ChatMessage.conversation_id
            == conversation_id
        )
        .order_by(
            ChatMessage.position.asc()
        )
        .offset(offset)
        .limit(limit)
    ).all()


# -------------------------------------
# 4. Ask a question
# -------------------------------------

@router.post(
    "/conversations/{conversation_id}/ask",
    response_model=AskResponse
)
def ask_question(
    conversation_id: uuid.UUID,
    request: AskRequest
):

    try:

        for event, data in ask_events(
            conversation_id,
            request,
            stream=False
        ):

            if event == "result":

                return data

    except (ChatError, DeepSeekError) as exc:

        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc)
        ) from exc

    except EmbeddingError as exc:

        raise HTTPException(
            status_code=503,
            detail="Embedding provider unavailable"
        ) from exc

    except RerankingError as exc:

        raise HTTPException(
            status_code=503,
            detail="Reranking provider unavailable"
        ) from exc

    raise HTTPException(
        status_code=500,
        detail="No answer returned"
    )


# -------------------------------------
# 5. Streaming question endpoint
# -------------------------------------

def encode_sse(
    event: str,
    data
) -> str:

    payload = json.dumps(
        jsonable_encoder(data),
        ensure_ascii=False
    )

    return (
        f"event: {event}\n"
        f"data: {payload}\n\n"
    )


@router.post(
    "/conversations/{conversation_id}/ask/stream"
)
def stream_question(
    conversation_id: uuid.UUID,
    request: AskRequest
):

    def generate():

        try:

            for event, data in ask_events(
                conversation_id,
                request,
                stream=True
            ):

                yield encode_sse(
                    event,
                    data
                )

        except (ChatError, DeepSeekError) as exc:

            yield encode_sse(
                "error",
                {
                    "status_code": exc.status_code,
                    "message": str(exc)
                }
            )

        except EmbeddingError:

            yield encode_sse(
                "error",
                {
                    "status_code": 503,
                    "message":
                        "Embedding provider unavailable"
                }
            )

        except RerankingError:

            yield encode_sse(
                "error",
                {
                    "status_code": 503,
                    "message":
                        "Reranking provider unavailable"
                }
            )

        except Exception:

            logger.exception(
                "Chat streaming failed"
            )

            yield encode_sse(
                "error",
                {
                    "status_code": 500,
                    "message":
                        "An unexpected error occurred"
                }
            )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )