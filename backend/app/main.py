from fastapi import FastAPI

from app.api.videos import router as videos_router

from app.api.knowledge import router as knowledge_router


app = FastAPI(
    title="VidMentor",
    description=(
        "RAG-based AI teaching assistant "
        "for video learning"
    ),
    version="0.2.0"
)


app.include_router(
    videos_router,
    prefix="/api/v1"
)


app.include_router(
    knowledge_router,
    prefix="/api/v1"
)


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "VidMentor"
    }