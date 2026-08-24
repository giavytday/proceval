"""Async LLM clients for the evaluation harness.

Provides an OpenAI-compatible chat-completions client with retries and
sliding-window rate limiting, plus a fully deterministic
:class:`MockModelClient` used for offline pipeline testing. The mock replays
stored reference solutions and can deterministically corrupt every k-th
sample to exercise failure categorization.
"""

from __future__ import annotations

import asyncio
import os
import time
from abc import ABC, abstractmethod
from collections import Counter, deque
from collections.abc import Mapping
from enum import StrEnum
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    import httpx

PROBLEM_ID_MARKER: str = "# problem_id:"
_DOMAIN_MARKER: str = "# domain:"


class Completion(NamedTuple):
    """A model response paired with its request latency and token usage."""

    text: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


def estimate_tokens(text: str) -> int:
    """Deterministic ~4-chars-per-token estimate used when usage is absent."""
    return max(1, len(text) // 4)


class CorruptionMode(StrEnum):
    """Deterministic corruption styles applied by :class:`MockModelClient`."""

    NONE = "none"
    WRONG_ANSWER = "wrong_answer"
    SYNTAX_ERROR = "syntax_error"
    INFINITE_LOOP = "infinite_loop"


def extract_problem_id(prompt: str) -> str | None:
    """Parse the problem id marker line from a harness prompt."""
    for line in prompt.splitlines():
        stripped = line.strip()
        if stripped.startswith(PROBLEM_ID_MARKER):
            return stripped[len(PROBLEM_ID_MARKER) :].strip()
    return None


class BaseModelClient(ABC):
    """Interface every evaluation client implements."""

    model_name: str

    @abstractmethod
    async def complete(self, prompt: str) -> Completion:
        """Return one completion for ``prompt``."""

    async def aclose(self) -> None:  # noqa: B027 - optional lifecycle hook, not abstract
        """Release underlying resources; the default is a no-op."""


class MockModelClient(BaseModelClient):
    """Deterministic offline client that replays stored reference solutions.

    The client looks up the ``# problem_id:`` marker in the prompt and returns
    the corresponding solution wrapped in a markdown fence (exercising code
    extraction). When ``corruption`` differs from :attr:`CorruptionMode.NONE`,
    exactly one sample per ``fail_period`` (the sample at index
    ``fail_offset % fail_period``, counted per problem) is corrupted:

    * ``wrong_answer`` -- appends a second, incorrect ``print`` statement.
    * ``syntax_error`` -- prepends a syntactically invalid definition.
    * ``infinite_loop`` -- appends a long sleep so the sandbox watchdog kills it.
    """

    def __init__(
        self,
        solutions: Mapping[str, str],
        *,
        model_name: str = "mock-gpt",
        corruption: str | CorruptionMode = CorruptionMode.NONE,
        fail_period: int = 3,
        fail_offset: int = 2,
    ) -> None:
        self.model_name = model_name
        self.solutions = dict(solutions)
        self.corruption = CorruptionMode(corruption)
        if fail_period <= 0:
            raise ValueError(f"fail_period must be positive, got {fail_period}")
        if not 0 <= fail_offset < fail_period:
            raise ValueError(f"fail_offset must be within [0, fail_period), got {fail_offset}")
        self.fail_period = fail_period
        self.fail_offset = fail_offset
        self._call_counts: Counter[str] = Counter()

    async def complete(self, prompt: str) -> Completion:
        started = time.perf_counter()
        await asyncio.sleep(0)
        problem_id = extract_problem_id(prompt)
        source = self.solutions.get(problem_id or "", "print(0)")
        call_index = self._call_counts[problem_id or "<unknown>"]
        self._call_counts[problem_id or "<unknown>"] += 1

        should_fail = (
            self.corruption is not CorruptionMode.NONE
            and call_index % self.fail_period == self.fail_offset % self.fail_period
        )
        if should_fail:
            source = self._corrupt(source, self.corruption)

        latency_ms = (time.perf_counter() - started) * 1000.0
        fenced = f"```python\n{source.rstrip()}\n```"
        return Completion(
            text=fenced,
            latency_ms=latency_ms,
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(fenced),
        )

    @staticmethod
    def _corrupt(source: str, mode: CorruptionMode) -> str:
        if mode is CorruptionMode.WRONG_ANSWER:
            return f"{source.rstrip()}\nprint(987654)\n"
        if mode is CorruptionMode.SYNTAX_ERROR:
            return f"def definitely_broken(:\n{source}"
        if mode is CorruptionMode.INFINITE_LOOP:
            return f"{source.rstrip()}\nimport time\ntime.sleep(120)\n"
        return source


class _ResilientHTTPClient(BaseModelClient):
    """Shared HTTP machinery: rate limiting, retries, backoff, timeouts.

    Subclasses implement :meth:`complete` on top of :meth:`request_json`,
    which returns the parsed JSON body and request latency while transparently
    retrying transport errors (including timeouts) and 429/5xx responses with
    exponential backoff that honors ``Retry-After``.
    """

    RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        *,
        temperature: float = 0.2,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        requests_per_minute: int = 60,
        transport: object | None = None,
    ) -> None:
        import httpx

        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.requests_per_minute = max(1, requests_per_minute)
        self._request_times: deque[float] = deque()
        self._lock = asyncio.Lock()
        self._client: httpx.AsyncClient | None = None
        self._httpx = httpx
        self._transport = transport

    async def _ensure_client(self, headers: dict[str, str]) -> Any:
        if self._client is None:
            merged_headers = {"Content-Type": "application/json", **headers}
            client_kwargs: dict[str, Any] = {
                "timeout": self.timeout_seconds,
                "headers": merged_headers,
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            self._client = self._httpx.AsyncClient(**client_kwargs)
        return self._client

    async def _acquire_slot(self) -> None:
        """Block until the sliding window has capacity for one more request."""
        async with self._lock:
            while True:
                now = time.monotonic()
                window_start = now - 60.0
                while self._request_times and self._request_times[0] < window_start:
                    self._request_times.popleft()
                if len(self._request_times) < self.requests_per_minute:
                    self._request_times.append(now)
                    return
                wait_seconds = self._request_times[0] + 60.0 - now
                if wait_seconds <= 0:
                    continue
                await asyncio.sleep(wait_seconds)

    def _backoff_delay(self, attempt: int, error: Exception | None) -> float:
        retry_after = getattr(getattr(error, "response", None), "headers", {}).get("Retry-After")
        if retry_after:
            try:
                return min(float(retry_after), 30.0)
            except ValueError:
                pass
        return min(0.5 * (2**attempt), 30.0)

    async def request_json(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any], float]:
        """POST ``payload`` and return ``(json_body, latency_ms)`` with retries."""
        client = await self._ensure_client(headers)

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            await self._acquire_slot()
            started = time.perf_counter()
            try:
                response = await client.post(url, json=payload)
            except self._httpx.TransportError as error:
                last_error = error
            else:
                latency_ms = (time.perf_counter() - started) * 1000.0
                if response.status_code in self.RETRYABLE_STATUS_CODES:
                    last_error = self._httpx.HTTPStatusError(
                        f"retryable status {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                else:
                    response.raise_for_status()
                    return response.json(), latency_ms
            if attempt < self.max_retries:
                await asyncio.sleep(self._backoff_delay(attempt, last_error))

        raise RuntimeError(
            f"request failed after {self.max_retries + 1} attempts: {last_error}"
        ) from last_error

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class OpenAICompatibleClient(_ResilientHTTPClient):
    """Client for OpenAI-compatible ``/chat/completions`` endpoints."""

    def __init__(
        self,
        model_name: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        *,
        temperature: float = 0.2,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        requests_per_minute: int = 60,
        transport: object | None = None,
    ) -> None:
        super().__init__(
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            requests_per_minute=requests_per_minute,
            transport=transport,
        )
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._endpoint = f"{self.base_url}/chat/completions"

    async def complete(self, prompt: str) -> Completion:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body, latency_ms = await self.request_json(self._endpoint, headers, payload)
        content = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {}) or {}
        return Completion(
            text=content,
            latency_ms=latency_ms,
            prompt_tokens=int(usage.get("prompt_tokens", estimate_tokens(prompt))),
            completion_tokens=int(usage.get("completion_tokens", estimate_tokens(content))),
        )


class Provider(StrEnum):
    """Supported inference providers for live evaluation."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OPENROUTER = "openrouter"
    CUSTOM = "custom"


PROVIDER_DEFAULT_BASE_URLS: dict[Provider, str] = {
    Provider.OPENAI: "https://api.openai.com/v1",
    Provider.ANTHROPIC: "https://api.anthropic.com",
    Provider.OPENROUTER: "https://openrouter.ai/api/v1",
    Provider.CUSTOM: "https://api.openai.com/v1",
}

PROVIDER_ENV_KEYS: dict[Provider, str] = {
    Provider.OPENAI: "OPENAI_API_KEY",
    Provider.ANTHROPIC: "ANTHROPIC_API_KEY",
    Provider.OPENROUTER: "OPENROUTER_API_KEY",
    Provider.CUSTOM: "OPENAI_API_KEY",
}


def resolve_provider(
    model_name: str,
    *,
    explicit: str | Provider | None = None,
    base_url: str | None = None,
) -> Provider:
    """Infer the provider from the model name, explicit override, or base URL.

    ``claude*`` models route to Anthropic, ``openrouter/``-prefixed models to
    OpenRouter, and an explicit ``base_url`` pointing at a known provider host
    wins over name heuristics.
    """
    if explicit is not None:
        try:
            return Provider(explicit)
        except ValueError:
            known = ", ".join(member.value for member in Provider)
            raise ValueError(f"unknown provider {explicit!r}; expected one of: {known}") from None
    lowered = model_name.lower()
    if base_url and "openrouter.ai" in base_url:
        return Provider.OPENROUTER
    if base_url and "anthropic.com" in base_url:
        return Provider.ANTHROPIC
    if lowered.startswith("claude") or "anthropic" in lowered:
        return Provider.ANTHROPIC
    if lowered.startswith("openrouter/") or "/" in lowered:
        return Provider.OPENROUTER
    return Provider.OPENAI


class MultiProviderClient(_ResilientHTTPClient):
    """Live client spanning OpenAI, Anthropic, and OpenRouter-compatible APIs.

    API keys resolve from the constructor argument first, then from the
    provider's standard environment variable (``OPENAI_API_KEY``,
    ``ANTHROPIC_API_KEY``, ``OPENROUTER_API_KEY``). Prompt formatting and
    usage parsing are adapted per provider; token counts fall back to a
    deterministic estimate when a provider omits usage data.
    """

    def __init__(
        self,
        model_name: str,
        *,
        provider: str | Provider | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.2,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        requests_per_minute: int = 60,
        max_tokens: int = 1024,
        transport: object | None = None,
    ) -> None:
        super().__init__(
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            requests_per_minute=requests_per_minute,
            transport=transport,
        )
        self.model_name = model_name
        self.provider = resolve_provider(model_name, explicit=provider, base_url=base_url)
        self.base_url = (base_url or PROVIDER_DEFAULT_BASE_URLS[self.provider]).rstrip("/")
        resolved_key = api_key or os.environ.get(PROVIDER_ENV_KEYS[self.provider], "")
        if not resolved_key:
            env_key = PROVIDER_ENV_KEYS[self.provider]
            raise ValueError(
                f"no API key for provider {self.provider.value!r}; pass api_key or set ${env_key}"
            )
        self.api_key = resolved_key
        self.max_tokens = max_tokens

    def _endpoint_url(self) -> str:
        if self.provider is Provider.ANTHROPIC:
            return f"{self.base_url}/v1/messages"
        return f"{self.base_url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        if self.provider is Provider.ANTHROPIC:
            return {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if self.provider is Provider.OPENROUTER:
            headers["HTTP-Referer"] = "https://github.com/proceval/proceval"
            headers["X-Title"] = "proceval"
        return headers

    def _payload(self, prompt: str) -> dict[str, Any]:
        if self.provider is Provider.ANTHROPIC:
            return {
                "model": self.model_name,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
        return {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }

    async def complete(self, prompt: str) -> Completion:
        body, latency_ms = await self.request_json(
            self._endpoint_url(), self._headers(), self._payload(prompt)
        )
        if self.provider is Provider.ANTHROPIC:
            content = "".join(
                block.get("text", "")
                for block in body.get("content", [])
                if isinstance(block, dict)
            )
            usage = body.get("usage", {}) or {}
            prompt_tokens = int(usage.get("input_tokens", estimate_tokens(prompt)))
            completion_tokens = int(usage.get("output_tokens", estimate_tokens(content)))
        else:
            content = body["choices"][0]["message"]["content"]
            usage = body.get("usage", {}) or {}
            prompt_tokens = int(usage.get("prompt_tokens", estimate_tokens(prompt)))
            completion_tokens = int(usage.get("completion_tokens", estimate_tokens(content)))
        return Completion(
            text=content,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


__all__ = [
    "BaseModelClient",
    "Completion",
    "CorruptionMode",
    "MockModelClient",
    "MultiProviderClient",
    "OpenAICompatibleClient",
    "PROBLEM_ID_MARKER",
    "PROVIDER_DEFAULT_BASE_URLS",
    "PROVIDER_ENV_KEYS",
    "Provider",
    "estimate_tokens",
    "extract_problem_id",
    "resolve_provider",
]
