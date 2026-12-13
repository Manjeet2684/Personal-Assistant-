import sys
from types import SimpleNamespace

import pytest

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
