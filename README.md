# VIDmentor

**A retrieval-augmented learning assistant for YouTube videos.**

VIDmentor is a Python/FastAPI backend that transforms YouTube transcripts into a searchable knowledge base. A learner can submit a video, index its transcript, ask a natural-language question, and retrieve the most relevant passages with direct links to the corresponding moments in the video.

The project aims to reduce the time spent manually searching long lectures. Rather than downloading audio and running a heavy transcription model locally, VIDmentor retrieves transcripts through Supadata and performs embedding and search locally using Ollama and PostgreSQL.

> **Project status:** Phase 1 (transcript ingestion) and Phase 2 (knowledge indexing and semantic retrieval) are implemented. The current API returns source passages, not LLM-generated answers. Grounded answer generation and the learner-facing interface are planned next.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white) ![Ollama](https://img.shields.io/badge/Ollama-BGE--M3-black) ![pgvector](https://img.shields.io/badge/pgvector-1024_dimensions-6D28D9)

## Table of contents

- [Features](#features)
- [Architecture and workflow](#architecture-and-workflow)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Database design](#database-design)
- [Getting started](#getting-started)
- [API reference](#api-reference)
- [Manual demo](#manual-demo)
- [Testing and troubleshooting](#testing-and-troubleshooting)
- [Current limitations and roadmap](#current-limitations-and-roadmap)

## Features

- **Automated ingestion:** Validate and canonicalize YouTube links, fetch transcripts through Supadata, normalize text and timestamps, and persist them in PostgreSQL.
- **Job progress:** Submit ingestion and indexing work using FastAPI background tasks and poll the corresponding status endpoints.
- **Timestamp-aware chunking:** Split transcripts into token-bounded passages, retaining source timestamps and configurable overlap between chunks.
- **Local embeddings:** Generate 1,024-dimensional BGE-M3 vectors with Ollama, validate the output, normalize vectors and retry transient provider failures.
- **Semantic retrieval:** Rank chunks from the selected video by cosine similarity using pgvector and return the original text, timestamp, ranking and elapsed retrieval time.
- **Source navigation:** Open a result directly at its start time in the original YouTube video.
- **Index reuse and rebuilding:** Reuse an existing completed index for the same model unless a rebuild is requested. Store each video/chunk position uniquely and replace old chunks in a database transaction.

## Architecture and workflow

```mermaid
flowchart TD
    U[API client / Swagger UI] --> A[FastAPI]
    A -->|Submit video URL| V[URL validation and ingestion]
    V --> S[Supadata transcript API]
    S --> N[Normalize transcript and timestamps]
    N --> DB[(PostgreSQL + pgvector)]
    A -->|Start indexing| I[Knowledge indexing service]
    DB --> I
    I --> C[Timestamp-aware token chunking]
    C --> E[Ollama BGE-M3 embeddings]
    E -->|Store 1024-dimensional vectors| DB
    U -->|Natural-language query| A
    A --> R[Semantic retrieval service]
    R -->|Query embedding| O[Ollama BGE-M3]
    O --> R
    R -->|Cosine-distance ranking| DB
    DB --> R
    R --> A
    A -->|Ranked passages and YouTube timestamp links| U
```

### Phase 1: Video ingestion

1. A user submits a supported YouTube URL. The backend extracts the video ID and normalizes it to a canonical watch URL.
2. If an existing video has a reusable job, the API returns the existing IDs instead of starting another ingestion.
3. Otherwise, the API creates a video and a processing job and fetches the transcript in a background task.
4. Transcript segments are normalized to `text`, `start_ms` and `end_ms`, with language and full transcript text stored in the database.
5. The job is marked `completed` or `failed` and its progress is exposed to the client.

### Phase 2: Knowledge indexing

1. Once ingestion completes, the indexing endpoint claims the video using a row lock and checks for an existing active or completed index.
2. The chunking service uses the `cl100k_base` tokenizer as a reference token budget (400 tokens per chunk by default, with up to 80 overlapping tokens). It keeps timestamps, splits oversized segments, and preserves forward progress.
3. The embedding service sends chunks to the local Ollama `/api/embed` endpoint in batches of eight by default, using `bge-m3:latest`.
4. Vectors are checked for the expected dimension, finite values and nonzero norms, then L2-normalized.
5. The completed chunks replace the previous derived index atomically. Index progress and processed chunk counts are available through the API.

### Semantic search

1. Embed the user's query with the same model used for indexing.
2. Filter stored chunks by `video_id` and embedding model.
3. Calculate cosine distance in PostgreSQL and sort by ascending distance (with chunk order as a tie-breaker).
4. Convert distance to similarity (`1 - cosine_distance`) and return the top `k` passages with rank, formatted timestamps and YouTube links.

The indexing and query embeddings run locally, so they do not require Gemini embedding credits. New transcript retrieval still depends on Supadata.

## Technology stack

| Component | Technology | Purpose |
| --- | --- | --- |
| API | Python 3.12+, FastAPI, Uvicorn | REST endpoints and background jobs |
| Persistence | PostgreSQL, SQLAlchemy, psycopg | Store videos, jobs, transcripts and chunks |
| Schema migrations | Alembic | Version database schema |
| Transcript provider | Supadata, HTTPX | Fetch timestamped video transcripts |
| Chunking | tiktoken | Token-limited, timestamp-aware splitting |
| Embeddings | Ollama, BGE-M3, NumPy | Local vector generation and normalization |
| Search | pgvector | Cosine-distance ranking in PostgreSQL |
| Validation | Pydantic, pydantic-settings | Request schemas and environment settings |
| Development | uv, pytest | Dependency management and unit tests |

## Repository structure

```text
VIDmentor/
├── backend/
│   ├── app/
│   │   ├── api/                 # Video, job, index and search routes
│   │   ├── core/                # Application configuration
│   │   ├── db/                  # SQLAlchemy engine and sessions
│   │   ├── models/              # Database models
│   │   ├── schemas/             # Pydantic request/response contracts
│   │   ├── services/            # Ingestion, chunking, embeddings and retrieval
│   │   └── main.py              # FastAPI application
│   ├── migrations/              # Alembic revisions
│   └── tests/                   # Chunking unit tests
├── .env.example                 # Environment template
├── alembic.ini                  # Migration configuration
├── pyproject.toml               # Python project and dependencies
├── uv.lock                       # Locked dependencies
└── README.md
```

## Database design

| Table | Responsibility |
| --- | --- |
| `videos` | Canonical YouTube ID/URL, video status and language |
| `transcripts` | Normalized timestamped segments and full transcript |
| `processing_jobs` | Ingestion progress, status and errors |
| `knowledge_indexes` | One indexing record per video, with model and progress counts |
| `transcript_chunks` | Ordered passage text, start/end milliseconds, token count, model and `vector(1024)` embedding |

`transcript_chunks` has a unique constraint on `(video_id, chunk_index)`. Keeping the knowledge index record separate from its derived chunks lets the API report progress independently and reject searches until indexing is complete.

## Getting started

### 1. Prerequisites

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/)
- PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension installed on the server
- [Ollama](https://ollama.com/) running locally
- A [Supadata](https://supadata.ai/) API key for importing new video transcripts

### 2. Clone and install dependencies

```bash
git clone https://github.com/Viraj-1124/VIDmentor.git
cd VIDmentor
uv sync --locked
```

Run subsequent commands from the repository root. On Windows, use PowerShell; `uv run` uses the project's environment without requiring manual activation.

### 3. Prepare PostgreSQL

Create a fresh development database named `vidmentor` (for example, through pgAdmin or `psql`). Connect to **that database** and enable the installed vector extension:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

Verify that the extension is available and enabled:

```sql
SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';
```

If `vector` is unavailable, install pgvector for your PostgreSQL version before running the migrations.

### 4. Prepare Ollama

```bash
ollama pull bge-m3
ollama list
```

Start Ollama with `ollama serve` if it is not already running. Its default local API URL is `http://localhost:11434`.

### 5. Configure environment variables

Copy `.env.example` to `.env` (`Copy-Item .env.example .env` in PowerShell, or `cp .env.example .env` in Bash), and edit the values:

```dotenv
DATABASE_URL=postgresql+psycopg://postgres:YOUR_PASSWORD@localhost:5432/vidmentor
SUPADATA_API_KEY=YOUR_SUPADATA_KEY
SUPADATA_MODE=native

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_TIMEOUT=120
EMBEDDING_MODEL=bge-m3:latest
EMBEDDING_DIMENSION=1024
CHUNK_SIZE=400
CHUNK_OVERLAP=80
EMBEDDING_BATCH_SIZE=8
```

Use your actual database credentials and URL-encode special characters in the password when needed. `GEMINI_API_KEY` is optional in the current local-embedding implementation. Never commit `.env` or real secrets.

| Setting | Default | Notes |
| --- | --- | --- |
| `SUPADATA_MODE` | `native` | Fetch existing captions; `auto` or `generate` can incur transcription usage. |
| `EMBEDDING_MODEL` | `bge-m3:latest` | Stored and query vectors must use the same model. |
| `EMBEDDING_DIMENSION` | `1024` | Must match the current pgvector column and model output. |
| `CHUNK_SIZE` | `400` | Allowed range: 100–800 reference tokens. |
| `CHUNK_OVERLAP` | `80` | Must be nonnegative and less than chunk size. |
| `EMBEDDING_BATCH_SIZE` | `8` | Allowed range: 1–50. |
| `OLLAMA_TIMEOUT` | `120` seconds | Increase if needed for slower hardware; minimum 10. |

### 6. Apply migrations

```bash
uv run alembic upgrade head
uv run alembic current
```

> **Existing databases:** The migration from 768-dimensional Gemini embeddings to 1,024-dimensional BGE-M3 embeddings deletes derived transcript chunks and knowledge index records so they can be rebuilt. Back up existing data before upgrading or downgrading, and reindex affected videos afterward. For a first run, use the fresh development database above.

### 7. Run the API

```bash
uv run uvicorn app.main:app --app-dir backend --reload
```

Open [Swagger UI](http://127.0.0.1:8000/docs) for interactive requests, or [the health endpoint](http://127.0.0.1:8000/health) to confirm the app is running. The API base path is `http://127.0.0.1:8000/api/v1`.

## API reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Basic service health |
| POST | `/api/v1/videos` | Submit a YouTube URL for ingestion |
| GET | `/api/v1/jobs/{job_id}` | Poll ingestion progress |
| GET | `/api/v1/videos/{video_id}/transcript` | Fetch the stored transcript |
| POST | `/api/v1/videos/{video_id}/index` | Start or rebuild the knowledge index |
| GET | `/api/v1/videos/{video_id}/index` | Poll indexing progress |
| GET | `/api/v1/videos/{video_id}/chunks` | Inspect paginated stored chunks |
| POST | `/api/v1/videos/{video_id}/search` | Retrieve top-ranked semantic search results |

## Manual demo

All steps can be performed through Swagger UI without a frontend.

### 1. Submit a captioned YouTube lecture

`POST /api/v1/videos`

```json
{
  "youtube_url": "https://www.youtube.com/watch?v=REPLACE_WITH_VIDEO_ID"
}
```

Replace the placeholder with an actual 11-character video ID. Note the response's `video_id` and `job_id`.

### 2. Wait for ingestion

Call `GET /api/v1/jobs/{job_id}` until status is `completed`, then open `GET /api/v1/videos/{video_id}/transcript`. Confirm the returned segments contain text and timestamps.

### 3. Build the knowledge index

`POST /api/v1/videos/{video_id}/index`

```json
{
  "force_reindex": false
}
```

Poll `GET /api/v1/videos/{video_id}/index` until `status` is `completed` and `progress` is `100`. A completed index can be reused; set `force_reindex` to `true` to request a rebuild when needed.

### 4. Inspect the chunks

`GET /api/v1/videos/{video_id}/chunks?offset=0&limit=10`

Review chunk text, token count, chunk order and start/end times before running retrieval.

### 5. Search the lecture

`POST /api/v1/videos/{video_id}/search`

```json
{
  "query": "How does gradient descent update model parameters?",
  "top_k": 3
}
```

Use a question about the actual video. `query` accepts up to 2,000 characters; `top_k` ranges from 1 to 20 (default 5). A search response includes:

- The video ID, original query, requested `top_k`, result count and retrieval time in milliseconds.
- Each ranked chunk's text, chunk ID, token count, raw milliseconds, formatted start/end timestamps and cosine similarity.
- A `youtube_timestamp_url`, which opens the video at the chunk's starting second.

For a meaningful demo, try both a direct question and a paraphrase of the same lecture concept. Check whether the returned passages and links correspond to the relevant portion of the video.

## Testing and troubleshooting

### Chunking unit tests

The current repository includes a pytest suite for chunk creation, token bounds, timestamps, overlap, invalid inputs, oversized segments and content preservation. From the project root:

```bash
uv run python -m pytest -o pythonpath=backend backend/tests
```

### Manual verification checklist

- `/health` responds; a valid captioned video reaches ingestion status `completed`.
- Submitting the same video again reuses its existing video/job when eligible.
- Indexing completes with matching processed and total chunk counts.
- The chunk list contains timestamped text and respects the configured token budget.
- Search returns passages for the selected video, ordered by similarity, with working timestamp links.
- Empty queries or invalid `top_k` values are rejected; search before indexing returns HTTP 409.

### Common issues

| Symptom | What to check |
| --- | --- |
| Database connection refused | PostgreSQL is running; check `DATABASE_URL`. |
| Error mentioning `vector` or an unknown type | pgvector is installed and enabled in the target database; run the migrations. |
| Transcript unavailable | Choose a video with captions when using `native` mode; review provider quota before enabling AI transcription. |
| Index fails or search returns HTTP 503 | Ollama is running, BGE-M3 is downloaded, and the configured URL and timeout are correct. |
| Embedding dimension mismatch | Use BGE-M3 with 1,024 dimensions and the matching schema. |
| HTTP 409 on search | Wait for indexing to finish; rebuild after an embedding-model change. |

## Current limitations and roadmap

- [x] Phase 1 — YouTube ingestion, transcript normalization and persistent job tracking.
- [x] Phase 2 — Timestamp-aware chunking, local embeddings, indexing and semantic search.
- [ ] Phase 3 — Answer generation grounded in retrieved passages, with source citations.
- [ ] Retrieval quality evaluation (e.g. top-k timestamp relevance, latency, and out-of-scope queries).
- [ ] Learner-facing frontend and chat experience.
- [ ] Production deployment, authentication and a durable job queue.

The current backend is intended for local development. Background tasks execute within the API process; persistent job status does not guarantee that an interrupted task resumes automatically. The current semantic search ranks passages without performing answer generation or establishing that a question is answerable. These are intentional boundaries of the present milestone.

---

Developed by [Rushikesh Shinde](https://github.com/Viraj-1124).
