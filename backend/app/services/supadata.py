import time
import httpx
from app.core.config import settings

BASE_URL = "https://api.supadata.ai/v1"


class SupadataError(Exception):
    pass


class TranscriptUnavailableError(Exception):
    pass


def poll_transcript_job(
    client: httpx.Client,
    headers: dict,
    job_id: str,
) -> dict:
    deadline = time.monotonic() + 15 * 60

    while time.monotonic() < deadline:
        response = client.get(
            f"{BASE_URL}/transcript/{job_id}",
            headers=headers,
        )

        if response.status_code == 206:
            raise TranscriptUnavailableError("Transcript is unavailable")

        if response.status_code != 200:
            raise SupadataError(
                f"Transcript polling failed with HTTP {response.status_code}"
            )

        data = response.json()
        status = data.get("status")

        if status == "completed":
            result = data.get("result")
            if isinstance(result, dict):
                return result
            return data

        if status == "failed":
            raise SupadataError(
                f"Transcription failed: {data.get('error', 'unknown error')}"
            )

        if status not in {"queued", "active"}:
            raise SupadataError(
                f"Unexpected transcription status: {status}"
            )

        time.sleep(1)

    raise SupadataError("Transcript processing timed out")


def get_transcript(youtube_url: str) -> dict:
    headers = {
        "x-api-key": settings.supadata_api_key
    }

    timeout = httpx.Timeout(120.0, connect=15.0)

    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        response = client.get(
            f"{BASE_URL}/transcript",
            headers=headers,
            params={
                "url": youtube_url,
                "text": "false",
                "mode": settings.supadata_mode,
            },
        )

        # No native transcript available
        if response.status_code == 206:
            raise TranscriptUnavailableError(
                "No existing transcript was found. "
                "Try SUPADATA_MODE=auto to enable AI transcription."
            )

        # Asynchronous processing
        if response.status_code == 202:
            data = response.json()
            job_id = data.get("jobId")

            if not job_id:
                raise SupadataError("Supadata returned 202 without a Job ID")

            return poll_transcript_job(client, headers, job_id)

        # Handle other HTTP errors
        if response.status_code != 200:
            raise SupadataError(
                f"Supadata request failed with HTTP {response.status_code}"
            )

        return response.json()