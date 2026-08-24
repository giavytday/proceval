"""Tests for multi-provider live clients using httpx.MockTransport."""

from __future__ import annotations

import httpx
import pytest

from src.eval.client import (
    MultiProviderClient,
    OpenAICompatibleClient,
    Provider,
    resolve_provider,
)


def mock_transport(handler) -> httpx.MockTransport:  # type: ignore[no-untyped-def]
    return httpx.MockTransport(handler)


class TestProviderResolution:
    def test_model_name_heuristics(self) -> None:
        assert resolve_provider("claude-3-5-sonnet-latest") is Provider.ANTHROPIC
        assert resolve_provider("openrouter/meta-llama/lama-3") is Provider.OPENROUTER
        assert resolve_provider("gpt-4o-mini") is Provider.OPENAI

    def test_base_url_overrides_heuristics(self) -> None:
        assert (
            resolve_provider("some-model", base_url="https://openrouter.ai/api/v1")
            is Provider.OPENROUTER
        )
        assert (
            resolve_provider("claude-x", base_url="https://api.anthropic.com") is Provider.ANTHROPIC
        )

    def test_explicit_override_wins(self) -> None:
        assert resolve_provider("claude-x", explicit="openai") is Provider.OPENAI

    def test_unknown_provider_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown provider"):
            resolve_provider("m", explicit="quantum")


class TestMultiProviderTokenAccounting:
    def test_openai_usage_parsed(self) -> None:
        calls: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "print(42)"}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 34},
                },
            )

        client = MultiProviderClient(
            "gpt-4o",
            api_key="sk-test",
            transport=mock_transport(handler),
        )
        import asyncio

        result = asyncio.run(client.complete("hello world"))
        assert result.text == "print(42)"
        assert result.prompt_tokens == 120
        assert result.completion_tokens == 34
        assert calls[0].url.path.endswith("/chat/completions")
        assert calls[0].headers["Authorization"] == "Bearer sk-test"

    def test_anthropic_usage_and_headers(self) -> None:
        seen: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["x-api-key"] = request.headers.get("x-api-key", "")
            seen["version"] = request.headers.get("anthropic-version", "")
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": "answer = 7"}],
                    "usage": {"input_tokens": 55, "output_tokens": 11},
                },
            )

        import asyncio

        client = MultiProviderClient(
            "claude-3-5-sonnet-latest",
            provider="anthropic",
            api_key="sk-ant-test",
            transport=mock_transport(handler),
        )
        assert client.base_url == "https://api.anthropic.com"
        result = asyncio.run(client.complete("prompt here"))
        assert result.text == "answer = 7"
        assert result.prompt_tokens == 55
        assert result.completion_tokens == 11
        assert seen == {"x-api-key": "sk-ant-test", "version": "2023-06-01"}

    def test_fallback_estimate_when_usage_missing(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": {"content": "x" * 80}}]})

        import asyncio

        client = MultiProviderClient("gpt-4o", api_key="k", transport=mock_transport(handler))
        result = asyncio.run(client.complete("p" * 200))
        assert result.prompt_tokens == 50  # 200 // 4
        assert result.completion_tokens == 20  # 80 // 4

    def test_openrouter_extra_headers(self) -> None:
        seen: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["http-referer"] = request.headers.get("HTTP-Referer", "")
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            )

        import asyncio

        client = MultiProviderClient(
            "openrouter/qwen/qwen-2", api_key="k", transport=mock_transport(handler)
        )
        assert client.provider is Provider.OPENROUTER
        asyncio.run(client.complete("hi"))
        assert seen["http-referer"].startswith("https://")

    def test_env_key_resolution(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-env")
        client = MultiProviderClient(
            "claude-3-haiku", transport=mock_transport(lambda request: httpx.Response(200, json={}))
        )
        assert client.api_key == "sk-from-env"

    def test_missing_key_raises_actionable_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
            MultiProviderClient("openrouter/x/y")


class TestRetryAndTimeoutBehavior:
    def test_429_then_success_retries_with_backoff(self) -> None:
        attempts: list[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(1)
            if len(attempts) == 1:
                return httpx.Response(429, headers={"Retry-After": "0"}, json={})
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "fine"}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 4},
                },
            )

        import asyncio

        client = MultiProviderClient(
            "gpt-4o",
            api_key="k",
            max_retries=2,
            transport=mock_transport(handler),
        )
        result = asyncio.run(client.complete("p"))
        assert result.text == "fine"
        assert len(attempts) == 2

    def test_persistent_transport_error_raises_gracefully(self) -> None:
        attempts: list[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(1)
            raise httpx.ConnectTimeout("network unreachable")

        import asyncio

        client = OpenAICompatibleClient(
            "gpt-4o",
            api_key="k",
            max_retries=1,
            requests_per_minute=1000,
            transport=mock_transport(handler),
        )
        with pytest.raises(RuntimeError, match="attempts"):
            asyncio.run(client.complete("p"))
        assert len(attempts) == 2  # initial attempt + one retry

    def test_non_retryable_status_raises_immediately(self) -> None:
        attempts: list[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(1)
            return httpx.Response(401, json={"error": "bad key"})

        import asyncio

        client = MultiProviderClient(
            "gpt-4o",
            api_key="bad",
            max_retries=3,
            transport=mock_transport(handler),
        )
        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(client.complete("p"))
        assert len(attempts) == 1
