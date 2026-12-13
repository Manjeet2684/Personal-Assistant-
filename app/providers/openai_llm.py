import logging

from app.models import LLMResult
from app.providers.base import ProviderError

logger = logging.getLogger(__name__)

# Keep provider calls bounded. The SDK performs at most one retry for
# transient failures; application-level chat orchestration remains unchanged.
_REQUEST_TIMEOUT_SECONDS = 30.0
_MAX_RETRIES = 1
_SAFE_PROVIDER_ERROR = (
    "LLM provider request failed. Check provider availability and configuration."
)


class OpenAILLMProvider:
    name = "openai"

    def __init__(self, api_key: str, model: str, base_url: str | None = None) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self._client = None

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self):
        if self._client is None:
            if not self.api_key:
                raise ProviderError(
                    "OPENAI_API_KEY is not set. Chat requires an LLM provider; "
                    "search mode works without one."
                )
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:
                raise ProviderError("openai package is not installed.") from exc
            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=_REQUEST_TIMEOUT_SECONDS,
                max_retries=_MAX_RETRIES,
            )
        return self._client

    async def complete(self, *, system: str, user: str) -> LLMResult:
        client = self._get_client()
        try:
            response = await client.chat.completions.create(
                model=self.model,
                temperature=0.1,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
        except Exception as exc:  # noqa: BLE001
            # Log only the exception class. Upstream messages may contain URLs,
            # request fragments, or credentials and must not reach API clients.
            logger.warning("llm call failed: %s", type(exc).__name__)
            raise ProviderError(_SAFE_PROVIDER_ERROR) from exc

        usage = getattr(response, "usage", None)
        return LLMResult(
            text=(response.choices[0].message.content or "").strip(),
            model=self.model,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )
