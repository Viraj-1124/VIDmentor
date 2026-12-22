import time

import httpx
import numpy as np

from app.core.config import settings


class EmbeddingError(Exception):
    pass


class EmbeddingService:

    def __init__(self):

        self.model = settings.embedding_model

        self.dimension = settings.embedding_dimension

        self.client = httpx.Client(
            base_url=settings.ollama_base_url,
            timeout=settings.ollama_timeout
        )

    def close(self):

        self.client.close()

    def _normalize(
        self,
        values: list[float]
    ) -> list[float]:

        vector = np.asarray(
            values,
            dtype=np.float32
        )

        if vector.shape != (self.dimension,):

            raise EmbeddingError(
                f"Expected {self.dimension} dimensions, "
                f"received shape {vector.shape}"
            )

        if not np.all(np.isfinite(vector)):

            raise EmbeddingError(
                "Embedding contains invalid values"
            )

        norm = np.linalg.norm(vector)

        if norm == 0 or not np.isfinite(norm):

            raise EmbeddingError(
                "Invalid embedding norm"
            )

        return (vector / norm).tolist()

    def _embed(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        if not texts:
            return []

        if any(not text.strip() for text in texts):

            raise EmbeddingError(
                "Cannot embed empty text"
            )

        payload = {
            "model": self.model,
            "input": texts,
            "truncate": False,
            "keep_alive": "10m"
        }

        max_attempts = 3

        for attempt in range(max_attempts):

            try:

                response = self.client.post(
                    "/api/embed",
                    json=payload
                )

                response.raise_for_status()

                data = response.json()

                embeddings = data.get("embeddings")

                if not isinstance(embeddings, list):

                    raise EmbeddingError(
                        "No valid embeddings returned"
                    )

                if len(embeddings) != len(texts):

                    raise EmbeddingError(
                        "Embedding count mismatch"
                    )

                return [
                    self._normalize(vector)
                    for vector in embeddings
                ]

            except httpx.HTTPStatusError as exc:

                status_code = exc.response.status_code

                retryable = status_code in {
                    429, 500, 502, 503, 504
                }

                if (
                    not retryable
                    or attempt == max_attempts - 1
                ):

                    raise EmbeddingError(
                        f"Ollama returned HTTP {status_code}: "
                        f"{exc.response.text[:300]}"
                    ) from exc

            except httpx.RequestError as exc:

                if attempt == max_attempts - 1:

                    raise EmbeddingError(
                        "Unable to connect to Ollama "
                        "or embedding request timed out"
                    ) from exc

            except (ValueError, TypeError) as exc:

                raise EmbeddingError(
                    "Invalid embedding response"
                ) from exc

            time.sleep(2 ** attempt)

        raise EmbeddingError(
            "Embedding generation failed"
        )

    def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        return self._embed(texts)

    def embed_query(
        self,
        query: str
    ) -> list[float]:
        embeddings = self._embed([query])
        return embeddings[0]