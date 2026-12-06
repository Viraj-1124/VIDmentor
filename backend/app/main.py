from fastapi import FastAPI

from app.api.videos import router as video_router

app = FastAPI(
    title="VIDmentor API",
    description="AI-Powered video learning assistant",
    version="1.0.0"
)

app.include_router(
    video_router,
    prefix="/api/v1"
)

@app.get("/health")
def health_check():
    return{
        "status": "healthy",
        "application": "VIDmentor"
    }

