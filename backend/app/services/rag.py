import time
import uuid

from sqlalchemy import select, update, func
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import SessionLocal

from app.models.chat import (
    ChatConversation,
    ChatMessage
)

from app.models.video import Video

from app.models.knowledge_index import KnowledgeIndex

from app.schemas.chat import (
    AskRequest,
    AskResponse,
    LLMCall
)

from app.services.advanced_retrieval import retrieve

from app.services.deepseek import (
    DeepSeekService,
    DeepSeekError
)

from app.services.prompts import (
    build_rewrite_messages,
    build_answer_messages
)

from app.services.citations import (
    build_sources,
    validate_answer,
    ABSTENTION_MESSAGE
)


class ChatError(Exception):

    def __init__(
        self,
        status_code: int,
        message: str
    ):

        super().__init__(message)

        self.status_code = status_code


def require_ready_index(
    db: Session,
    video_id: uuid.UUID,
    method: str
):

    index = db.get(
        KnowledgeIndex,
        video_id
    )

    if index is None or index.status != "completed":

        raise ChatError(
            409,
            "Knowledge index is not ready"
        )

    if (
        method != "lexical"
        and index.embedding_model
        != settings.embedding_model
    ):

        raise ChatError(
            409,
            "Embedding model changed. Reindex the video."
        )


def find_saved_response(
    db: Session,
    conversation_id: uuid.UUID,
    request: AskRequest
) -> AskResponse | None:

    messages = db.scalars(
        select(ChatMessage).where(
            ChatMessage.conversation_id
            == conversation_id,

            ChatMessage.request_id
            == request.request_id
        )
    ).all()

    if not messages:

        return None

    user = next(
        (
            message
            for message in messages
            if message.role == "user"
        ),
        None
    )

    assistant = next(
        (
            message
            for message in messages
            if message.role == "assistant"
        ),
        None
    )

    if user is None or assistant is None:

        raise ChatError(
            409,
            "Incomplete saved conversation turn"
        )

    saved_request = user.details.get(
        "request"
    )

    if saved_request != request.model_dump(
        mode="json"
    ):

        raise ChatError(
            409,
            "Request ID was already used for different input"
        )

    saved = AskResponse.model_validate(
        assistant.details["response"]
    )

    return saved.model_copy(
        update={
            "replayed": True
        }
    )


def load_conversation_state(
    conversation_id: uuid.UUID,
    request: AskRequest
) -> dict | AskResponse:

    with SessionLocal() as db:

        conversation = db.get(
            ChatConversation,
            conversation_id
        )

        if conversation is None:

            raise ChatError(
                404,
                "Conversation not found"
            )

        saved = find_saved_response(
            db,
            conversation_id,
            request
        )

        if saved is not None:

            return saved

        video = db.get(
            Video,
            conversation.video_id
        )

        if video is None:

            raise ChatError(
                404,
                "Video not found"
            )

        require_ready_index(
            db,
            video.id,
            request.method
        )

        messages = db.scalars(
            select(ChatMessage)
            .where(
                ChatMessage.conversation_id
                == conversation_id
            )
            .order_by(
                ChatMessage.position.desc()
            )
            .limit(
                settings.rag_history_messages
            )
        ).all()

        history = [
            {
                "role": message.role,

                # Bound historical context size.
                "content": message.content[:1200]
            }
            for message in reversed(messages)
        ]

        return {
            "conversation_id": conversation.id,

            "video_id": video.id,

            "youtube_video_id":
                video.youtube_video_id,

            "revision": conversation.revision,

            "title": conversation.title,

            "history": history
        }


def persist_answer(
    state: dict,
    request: AskRequest,
    response: AskResponse
) -> AskResponse:

    conversation_id = state["conversation_id"]

    revision = state["revision"]

    with SessionLocal() as db:

        changes = {
            "revision": revision + 1,

            "updated_at": func.now()
        }

        if (
            revision == 0
            and state["title"] == "New conversation"
        ):

            changes["title"] = request.question[:200]

        # Optimistic concurrency control:
        # update only if no other question has
        # changed the conversation.

        result = db.execute(
            update(ChatConversation)
            .where(
                ChatConversation.id
                == conversation_id,

                ChatConversation.revision
                == revision
            )
            .values(**changes)
            .execution_options(
                synchronize_session=False
            )
        )

        if result.rowcount != 1:

            db.rollback()

            saved = find_saved_response(
                db,
                conversation_id,
                request
            )

            if saved is not None:

                return saved

            raise ChatError(
                409,
                "Conversation changed during processing. "
                "Please retry the question."
            )

        user_message = ChatMessage(
            conversation_id=conversation_id,

            request_id=request.request_id,

            position=(revision * 2) + 1,

            role="user",

            content=request.question,

            details={
                "request": request.model_dump(
                    mode="json"
                )
            }
        )

        assistant_message = ChatMessage(
            id=response.message_id,

            conversation_id=conversation_id,

            request_id=request.request_id,

            position=(revision * 2) + 2,

            role="assistant",

            content=response.answer,

            details={
                "response": response.model_dump(
                    mode="json"
                )
            }
        )

        db.add_all([
            user_message,
            assistant_message
        ])

        db.commit()

        return response


def ask_events(
    conversation_id: uuid.UUID,
    request: AskRequest,
    stream: bool = False
):

    started = time.perf_counter()

    # ------------------------------------
    # 1. Load conversation and history
    # ------------------------------------

    yield "status", {
        "stage": "loading_conversation"
    }

    state = load_conversation_state(
        conversation_id,
        request
    )

    # Previously completed request.
    # No new retrieval or API usage.

    if isinstance(state, AskResponse):

        yield "result", state

        return

    history = state["history"]

    retrieval_query = request.question

    llm_calls = []

    llm = DeepSeekService()

    # ------------------------------------
    # 2. Rewrite contextual follow-ups
    # ------------------------------------

    if history and request.rewrite_followups:

        yield "status", {
            "stage": "rewriting_question"
        }

        rewritten = llm.complete_json(
            messages=build_rewrite_messages(
                question=request.question,
                history=history
            ),
            max_tokens=192
        )

        llm_calls.append(
            LLMCall(
                operation="rewrite",
                model=rewritten.model,
                usage=rewritten.usage,
                latency_ms=rewritten.latency_ms
            )
        )

        candidate_query = rewritten.data.get(
            "query"
        )

        if (
            isinstance(candidate_query, str)
            and candidate_query.strip()
            and len(candidate_query) <= 2000
        ):

            retrieval_query = (
                candidate_query.strip()
            )

    # ------------------------------------
    # 3. Advanced retrieval
    # ------------------------------------

    yield "status", {
        "stage": "retrieving_context"
    }

    with SessionLocal() as db:

        require_ready_index(
            db,
            state["video_id"],
            request.method
        )

        retrieval = retrieve(
            db=db,

            video_id=state["video_id"],

            youtube_video_id=state[
                "youtube_video_id"
            ],

            query=retrieval_query,

            method=request.method,

            top_k=request.top_k,

            candidate_k=request.candidate_k,

            max_context_tokens=(
                settings.rag_context_tokens
            ),

            overlap_threshold=0.65
        )

    sources = build_sources(
        retrieval["context_chunks"]
    )

    # ------------------------------------
    # 4. Handle missing context
    # ------------------------------------

    if not sources:

        answerable = False

        answer = ABSTENTION_MESSAGE

        citations = []

        reason = "no_context"

    else:

        # --------------------------------
        # 5. Generate answer
        # --------------------------------

        yield "status", {
            "stage": "generating_answer"
        }

        messages = build_answer_messages(
            question=request.question,

            retrieval_query=retrieval_query,

            history=history,

            sources=sources
        )

        completion = None

        for event, data in llm.completion_events(
            messages=messages,

            max_tokens=settings.deepseek_max_tokens,

            stream=stream
        ):

            if event == "completion":

                completion = data

            else:

                yield event, data

        if completion is None:

            raise DeepSeekError(
                "No answer generated",
                status_code=502
            )

        llm_calls.append(
            LLMCall(
                operation="answer",

                model=completion.model,

                usage=completion.usage,

                latency_ms=completion.latency_ms
            )
        )

        # --------------------------------
        # 6. Validate citations
        # --------------------------------

        yield "status", {
            "stage": "validating_citations"
        }

        (
            answerable,
            answer,
            citations,
            reason
        ) = validate_answer(
            completion.data,
            sources
        )

    # ------------------------------------
    # 7. Calculate token usage
    # ------------------------------------

    if all(
        "total_tokens" in call.usage
        for call in llm_calls
    ):

        total_tokens = sum(
            call.usage["total_tokens"]
            for call in llm_calls
        )

    else:

        total_tokens = None

    response = AskResponse(
        conversation_id=conversation_id,

        video_id=state["video_id"],

        request_id=request.request_id,

        message_id=uuid.uuid4(),

        question=request.question,

        retrieval_query=retrieval_query,

        answer=answer,

        answerable=answerable,

        reason=reason,

        citations=citations,

        retrieval_method=request.method,

        context_token_count=retrieval[
            "context_token_count"
        ],

        retrieval_time_ms=retrieval[
            "retrieval_time_ms"
        ],

        llm_calls=llm_calls,

        total_tokens=total_tokens,

        latency_ms=round(
            (
                time.perf_counter()
                - started
            ) * 1000,
            2
        )
    )

    # ------------------------------------
    # 8. Save completed conversation turn
    # ------------------------------------

    yield "status", {
        "stage": "saving_conversation"
    }

    response = persist_answer(
        state,
        request,
        response
    )

    yield "result", response