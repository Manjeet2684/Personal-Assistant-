import sys
from types import SimpleNamespace

import pytest
from openai import AsyncOpenAI as RealAsyncOpenAI

from app.providers.base import ProviderError
from app.providers.openai_llm import OpenAILLMProvider


class FakeAsyncOpenAI:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.failure = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        if self.failure:
            raise self.failure
        message = SimpleNamespace(content="  grounded response  ")
        choice = SimpleNamespace(message=message)
        usage = SimpleNamespace(prompt_tokens=12, completion_tokens=7)
        return SimpleNamespace(choices=[choice], usage=usage)


@pytest.mark.asyncio
async def test_client_uses_bounded_timeout_and_limited_retries(monkeypatch):
    clients = []

    def factory(**kwargs):
        client = FakeAsyncOpenAI(**kwargs)
        clients.append(client)
        return client

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(AsyncOpenAI=factory))
    provider = OpenAILLMProvider(api_key="test-key", model="test-model")

    result = await provider.complete(system="system", user="question")

    assert clients[0].kwargs["timeout"] == 30.0
    assert clients[0].kwargs["max_retries"] == 1
    assert result.text == "grounded response"
    assert result.input_tokens == 12
    assert result.output_tokens == 7


@pytest.mark.asyncio
async def test_provider_error_does_not_expose_upstream_exception_details(monkeypatch):
    client = FakeAsyncOpenAI(api_key="test-key")
    client.failure = RuntimeError("authorization token=do-not-leak")
    monkeypatch.setitem(
        sys.modules, "openai", SimpleNamespace(AsyncOpenAI=lambda **kwargs: client)
    )
    provider = OpenAILLMProvider(api_key="test-key", model="test-model")

    with pytest.raises(ProviderError) as raised:
        await provider.complete(system="system", user="question")

    assert "do-not-leak" not in str(raised.value)
    assert str(raised.value) == (
        "LLM provider request failed. Check provider availability and configuration."
    )


@pytest.mark.asyncio
async def test_missing_api_key_keeps_actionable_configuration_error():
    provider = OpenAILLMProvider(api_key="", model="test-model")

    with pytest.raises(ProviderError, match="OPENAI_API_KEY is not set"):
        await provider.complete(system="system", user="question")


@pytest.mark.asyncio
async def test_sdk_retries_transient_server_error_once_with_mock_transport(monkeypatch):
    import httpx
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, json={"error": {"message": "temporary outage"}})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "recovered response"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    clients = []

    def factory(**kwargs):
        kwargs["base_url"] = "https://provider.test/v1"
        kwargs["http_client"] = http_client
        client = RealAsyncOpenAI(**kwargs)
        clients.append(client)
        return client

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(AsyncOpenAI=factory))
    provider = OpenAILLMProvider(api_key="test-key", model="test-model")

    try:
        result = await provider.complete(system="system", user="question")
    finally:
        await http_client.aclose()

    assert attempts == 2
    assert result.text == "recovered response"
    assert len(clients) == 1


@pytest.mark.asyncio
async def test_sdk_retries_read_timeout_once_with_mock_transport(monkeypatch):
    import httpx
    from openai import AsyncOpenAI

    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("simulated read timeout", request=request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "recovered after timeout"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    def factory(**kwargs):
        kwargs["base_url"] = "https://provider.test/v1"
        kwargs["http_client"] = http_client
        return RealAsyncOpenAI(**kwargs)

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(AsyncOpenAI=factory))
    provider = OpenAILLMProvider(api_key="test-key", model="test-model")

    try:
        result = await provider.complete(system="system", user="question")
    finally:
        await http_client.aclose()

    assert attempts == 2
    assert result.text == "recovered after timeout"


@pytest.mark.asyncio
async def test_sdk_stops_after_configured_retry_budget(monkeypatch):
    import httpx
    from openai import AsyncOpenAI

    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, json={"error": {"message": "still unavailable"}})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    def factory(**kwargs):
        return AsyncOpenAI(
            **kwargs,
            base_url="https://provider.test/v1",
            http_client=http_client,
        )

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(AsyncOpenAI=factory))
    provider = OpenAILLMProvider(api_key="test-key", model="test-model")

    try:
        with pytest.raises(ProviderError) as raised:
            await provider.complete(system="system", user="question")
    finally:
        await http_client.aclose()

    assert attempts == 2
    assert str(raised.value) == (
        "LLM provider request failed. Check provider availability and configuration."
    )
