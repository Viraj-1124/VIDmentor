import json
import time

from dataclasses import dataclass
from typing import Any, Iterator

import httpx

from app.core.config import settings


class DeepSeekError(Exception):

    def __init__(
        self,
        message: str,
        status_code: int = 503
    ):

        super().__init__(message)

        self.status_code = status_code


@dataclass
class Completion:
    data: dict[str, Any]
    model: str
    usage: dict[str, int]
    latency_ms: float


class DeepSeekService:

    BASE_URL = "https://api.deepseek.com"

    def __init__(self):

        self.model = settings.deepseek_model

    def completion_events(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        stream: bool = False
    ) -> Iterator[tuple[str, Any]]:

        key = settings.deepseek_api_key

        if not key or not key.get_secret_value():

            raise DeepSeekError(
                "DeepSeek API key is not configured"
            )

        payload = {
            "model": self.model,

            "messages": messages,

            "thinking": {
                "type": "disabled"
            },

            "response_format": {
                "type": "json_object"
            },

            "temperature": 0.2,

            "max_tokens": max_tokens,

            "stream": stream
        }

        if stream:

            payload["stream_options"] = {
                "include_usage": True
            }

        headers = {
            "Authorization": (
                f"Bearer {key.get_secret_value()}"
            )
        }

        timeout = httpx.Timeout(
            settings.deepseek_timeout,
            connect=10.0
        )

        started = time.perf_counter()

        usage = {}

        model = self.model

        finish_reason = None

        try:

            with httpx.Client(
                base_url=self.BASE_URL,
                headers=headers,
                timeout=timeout
            ) as client:

                # Normal JSON response.

                if not stream:

                    response = client.post(
                        "/chat/completions",
                        json=payload
                    )

                    response.raise_for_status()

                    result = response.json()

                    choice = result["choices"][0]

                    content = (
                        choice["message"]["content"]
                    )

                    finish_reason = (
                        choice.get("finish_reason")
                    )

                    usage = result.get("usage") or {}

                    model = result.get(
                        "model",
                        self.model
                    )

                # Streaming JSON response.

                else:

                    parts = []

                    received_chars = 0

                    last_update = 0

                    stream_finished = False

                    with client.stream(
                        "POST",
                        "/chat/completions",
                        json=payload
                    ) as response:

                        response.raise_for_status()

                        for line in response.iter_lines():

                            if not line.startswith("data:"):
                                continue

                            raw = line[5:].strip()

                            if raw == "[DONE]":

                                stream_finished = True

                                break

                            if not raw:
                                continue

                            event = json.loads(raw)

                            if event.get("error"):

                                raise DeepSeekError(
                                    "DeepSeek streaming failed"
                                )

                            if event.get("usage"):

                                usage = event["usage"]

                            model = event.get(
                                "model",
                                model
                            )

                            choices = event.get(
                                "choices",
                                []
                            )

                            if not choices:
                                continue

                            choice = choices[0]

                            delta = choice.get(
                                "delta",
                                {}
                            )

                            part = delta.get("content")

                            if isinstance(part, str):

                                parts.append(part)

                                received_chars += len(part)

                                if (
                                    received_chars
                                    - last_update
                                    >= 200
                                ):

                                    yield (
                                        "generation_progress",
                                        {
                                            "received_chars":
                                                received_chars
                                        }
                                    )

                                    last_update = received_chars

                            if choice.get("finish_reason"):

                                finish_reason = (
                                    choice["finish_reason"]
                                )

                    if not stream_finished:

                        raise DeepSeekError(
                            "DeepSeek stream was interrupted",
                            status_code=502
                        )

                    content = "".join(parts)

            if finish_reason != "stop":

                raise DeepSeekError(
                    "DeepSeek generation did not finish normally",
                    status_code=502
                )

            if not isinstance(content, str) or not content.strip():

                raise DeepSeekError(
                    "DeepSeek returned an empty response",
                    status_code=502
                )

            data = json.loads(content)

            if not isinstance(data, dict):

                raise DeepSeekError(
                    "Expected a JSON object from DeepSeek",
                    status_code=502
                )

            # Retain only numeric usage statistics.

            usage_fields = (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "prompt_cache_hit_tokens",
                "prompt_cache_miss_tokens"
            )

            normalized_usage = {
                field: usage[field]
                for field in usage_fields
                if type(usage.get(field)) is int
            }

            completion = Completion(
                data=data,
                model=model,
                usage=normalized_usage,
                latency_ms=round(
                    (
                        time.perf_counter()
                        - started
                    ) * 1000,
                    2
                )
            )

            yield "completion", completion

        except DeepSeekError:

            raise

        except httpx.TimeoutException as exc:

            raise DeepSeekError(
                "DeepSeek request timed out",
                status_code=504
            ) from exc

        except httpx.HTTPStatusError as exc:

            code = exc.response.status_code

            if code in {401, 402, 403}:

                message = (
                    "DeepSeek authorization or balance error"
                )

            elif code == 429:

                message = (
                    "DeepSeek rate limit exceeded"
                )

            else:

                message = (
                    f"DeepSeek provider returned HTTP {code}"
                )

            raise DeepSeekError(
                message,
                status_code=503
            ) from exc

        except httpx.RequestError as exc:

            raise DeepSeekError(
                "Unable to connect to DeepSeek"
            ) from exc

        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError
        ) as exc:

            raise DeepSeekError(
                "Invalid response received from DeepSeek",
                status_code=502
            ) from exc

    def complete_json(
        self,
        messages: list[dict[str, str]],
        max_tokens: int
    ) -> Completion:

        for event, result in self.completion_events(
            messages,
            max_tokens,
            stream=False
        ):

            if event == "completion":

                return result

        raise DeepSeekError(
            "No completion returned",
            status_code=502
        )