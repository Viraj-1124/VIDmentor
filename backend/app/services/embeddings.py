import numpy as np
import time

from google import genai
from google.genai import types, errors

from app.core.config import settings

class EmbeddingError(Exception):
    pass

class EmbeddingService:

    def __init__(self):
        self.client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=60000
            )
        )

        self.model = settings.embedding_model
        self.dimension = settings.embedding_dimension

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
                "Unexpected embedding dimenstion"
            )

        if not np.all(np.isfinite(vector)):
            raise EmbeddingError(
                "Embedding contains invalid values"
            )

        norm = np.linalg.norm(vector)

        if norm == 0:
            raise EmbeddingError(
                "Received zero-length embedding"
            )

        return (vector / norm).tolist()

    def _embed(
            self,
            texts: list[str],
            task_type: str
    ) -> list[list[float]]:
        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise EmbeddingError(
                "Cannot embed empty text"
            )

        max_retries = 3

        for attempt in range(max_retries):
            try:
                response = self.client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.dimension
                    )
                )

                if not response.embeddings:
                    raise EmbeddingError(
                        "No embeddings returned"
                    )

                if len(response.embeddings) != len(texts):
                    raise EmbeddingError(
                        "Embedding count mismatch"
                    )

                vectors = []

                for embedding in response.embeddings:

                    if not embedding.values:
                        raise EmbeddingError(
                            "Empty embedding returned"
                        )
                    
                    vectors.append(
                        self._normalize(
                            embedding.values
                        )
                    )

                return vectors

            except errors.APIError as exc:

                code = getattr(exc, "code", None)

                retryable = code in {
                    429, 500, 502, 503, 504
                }

                if (
                    not retryable
                    or attempt == max_retries - 1
                ):
                    raise EmbeddingError(
                        f"Gemini embedding request failed "
                        f"(status: {code})"
                    ) from exc

                wait_time = 2 ** attempt

                time.sleep(wait_time)

        raise EmbeddingError(
            "Embedding generation failed"
        )

    def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        return self._embed(
            texts=texts,
            task_type="RETRIEVAL_DOCUMENT"
        )


    def embed_query(
        self,
        query: str
    ) -> list[float]:

        embeddings = self._embed(
            texts=[query],
            task_type="RETRIEVAL_QUERY"
        )

        return embeddings[0]