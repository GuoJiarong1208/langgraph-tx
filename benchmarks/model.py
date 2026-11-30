"""Bounded Chat Completions requests shared by the recovery benchmarks."""

import asyncio
import json
import os
from datetime import timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from time import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from agentos import RepairAnswer


def _retry_delay(header: str | None) -> int | float | None:
    if not header:
        return None
    try:
        seconds = int(header)
    except ValueError:
        try:
            date = parsedate_to_datetime(header)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            return max(0, date.timestamp() - time())
        except (ValueError, TypeError, IndexError, OSError, OverflowError):
            return None
    return seconds if seconds >= 0 else None


def live_model(messages: list[dict], max_tokens: int, timeout: float) -> tuple[RepairAnswer, bool]:
    base_url = os.environ.get("AGENTOS_MODEL_BASE_URL", "https://api.deepseek.com").rstrip("/")
    payload = {
        "model": os.environ.get("AGENTOS_MODEL_ID", "deepseek-flash"),
        "messages": messages, "temperature": 0, "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    if base_url == "https://api.deepseek.com":
        payload["thinking"] = {"type": "disabled"}
    request = Request(
        f"{base_url}/chat/completions", json.dumps(payload).encode(),
        {"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        data = json.load(response)
    if not isinstance(data, dict):
        return RepairAnswer(None, failure="invalid_model_response"), False
    usage = data.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    counts = [usage.get(key) for key in ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens")]
    known = all(type(value) is int and value >= 0 for value in counts[:2])
    tokens = [value if type(value) is int and value >= 0 else 0 for value in counts]
    try:
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            return RepairAnswer(None, *tokens, failure="model_output_truncated"), known
        plan = json.loads(choice["message"]["content"])
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return RepairAnswer(None, *tokens, failure="invalid_model_response"), known
    failure = "null_model_response" if plan is None else None
    return RepairAnswer(plan, *tokens, failure=failure), known


class ModelBudget:
    def __init__(self, seconds: float, max_requests: int = 3) -> None:
        self.seconds = seconds
        self.max_requests = max_requests
        self.deadline: float | None = None
        self.retry_at = 0.0
        self.calls = 0
        self.unknown = 0
        self.truncations = 0
        self.usage = (0, 0, 0)

    def start(self) -> None:
        if self.deadline is None:
            self.deadline = asyncio.get_running_loop().time() + self.seconds

    @property
    def requests_left(self) -> int:
        return self.max_requests - self.calls

    def _defer_retry(self, delay: int | float | None = None) -> None:
        if delay is None:
            delay = self.calls
        self.retry_at = asyncio.get_running_loop().time() + min(delay, self.seconds)

    async def request(self, prompt: str, max_tokens: int) -> RepairAnswer:
        self.start()
        assert self.deadline is not None
        loop = asyncio.get_running_loop()
        if self.deadline <= max(loop.time(), self.retry_at):
            return RepairAnswer(None, failure="model_deadline_exceeded", retryable=False)
        if not self.requests_left:
            return RepairAnswer(None, failure="model_request_budget_exhausted", retryable=False)
        delay = self.retry_at - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)
        remaining = self.deadline - loop.time()
        if remaining <= 0:
            return RepairAnswer(None, failure="model_deadline_exceeded", retryable=False)
        self.calls += 1
        self.unknown += 1
        try:
            async with asyncio.timeout_at(self.deadline):
                answer, known = await asyncio.to_thread(
                    live_model, [{"role": "user", "content": prompt}], max_tokens,
                    remaining,
                )
        except TimeoutError:
            return RepairAnswer(None, failure="model_deadline_exceeded", retryable=False)
        except HTTPError as exc:
            retryable = exc.code in (408, 429) or exc.code >= 500
            if retryable:
                header = exc.headers.get("Retry-After") if exc.headers else None
                self._defer_retry(_retry_delay(header))
            exc.close()
            return RepairAnswer(None, failure=f"model_http_{exc.code}", retryable=retryable)
        except (OSError, HTTPException, ValueError):
            self._defer_retry()
            return RepairAnswer(None, failure="model_request_failed")
        if answer.failure and answer.retryable and answer.failure != "model_output_truncated":
            self._defer_retry()
        self.unknown -= int(known)
        self.truncations += int(answer.failure == "model_output_truncated")
        self.usage = tuple(a + b for a, b in zip(self.usage, (
            answer.input_tokens, answer.output_tokens, answer.cached_tokens,
        )))
        return answer

    def report(self) -> dict:
        return {
            "model_calls": self.calls, "model_usage_unknown": self.unknown,
            "truncations": self.truncations, "tokens": sum(self.usage[:2]), "cached_tokens": self.usage[2],
        }
