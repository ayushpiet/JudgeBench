from abc import ABC, abstractmethod
import time
from typing import List, Dict, Optional, Union
import httpx
from pydantic import BaseModel
from app.core.config import settings

# -------------------------------------------------------------
# Provider Exceptions
# -------------------------------------------------------------
class ProviderError(Exception):
    """Base exception for provider errors."""
    pass

class MissingAPIKeyError(ProviderError):
    """Raised when an API key is missing."""
    pass

class APIResponseError(ProviderError):
    """Raised when the API returns an error status code or failed response."""
    pass

class MalformedResponseError(ProviderError):
    """Raised when the API response structure is unexpected."""
    pass

class TimeoutError(ProviderError):
    """Raised when the API request times out."""
    pass


# -------------------------------------------------------------
# Response and Provider Abstraction
# -------------------------------------------------------------
class ProviderResponse(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    model: str
    provider: str

class LLMProvider(ABC):
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        default_model: Optional[str] = None,
        default_temperature: Optional[float] = None,
        default_max_tokens: Optional[int] = None,
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.default_model = default_model
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens

    @abstractmethod
    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> ProviderResponse:
        pass


# -------------------------------------------------------------
# Deterministic Mock Provider
# -------------------------------------------------------------
class MockLLMProvider(LLMProvider):
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        default_model: str = "mock-model",
        default_temperature: float = 0.0,
        default_max_tokens: int = 1024,
        responses: Optional[List[str]] = None,
        token_usage: Optional[tuple] = (10, 20),  # (input_tokens, output_tokens)
        latency_ms: float = 50.0,
    ):
        super().__init__(api_key, base_url, default_model, default_temperature, default_max_tokens)
        self.responses = responses or []
        self.response_index = 0
        self.token_usage = token_usage
        self.latency_ms = latency_ms
        self.default_mock_text = (
            '{"criteria": [{"name": "Default Mock Criteria", "score_a": 8.0, "score_b": 8.0, "reason": "mock"}], '
            '"overall_score_a": 8.0, "overall_score_b": 8.0, "winner": "A", "confidence": 0.9, "rationale": "mock"}'
        )

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> ProviderResponse:
        # Determine the response text to return deterministically
        if self.response_index < len(self.responses):
            text = self.responses[self.response_index]
            self.response_index += 1
        else:
            text = self.default_mock_text

        input_tok, output_tok = self.token_usage
        total_tok = input_tok + output_tok

        return ProviderResponse(
            text=text,
            input_tokens=input_tok,
            output_tokens=output_tok,
            total_tokens=total_tok,
            latency_ms=self.latency_ms,
            model=model or self.default_model,
            provider="mock"
        )


# -------------------------------------------------------------
# Real OpenAI-Compatible Provider
# -------------------------------------------------------------
class OpenAICompatibleProvider(LLMProvider):
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        default_model: str = "gpt-4o",
        default_temperature: float = 0.0,
        default_max_tokens: int = 1024,
    ):
        super().__init__(api_key, base_url, default_model, default_temperature, default_max_tokens)

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> ProviderResponse:
        api_key = self.api_key
        if not api_key:
            raise MissingAPIKeyError("API key is missing for OpenAICompatibleProvider.")

        base_url = self.base_url or "https://api.openai.com/v1"
        url = f"{base_url.rstrip('/')}/chat/completions"

        target_model = model or self.default_model
        target_temp = temperature if temperature is not None else self.default_temperature
        target_max_tokens = max_tokens if max_tokens is not None else self.default_max_tokens

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": target_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": target_temp,
            "max_tokens": target_max_tokens
        }

        start_time = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as e:
            raise TimeoutError(f"Request to provider timed out: {e}") from e
        except Exception as e:
            raise ProviderError(f"HTTP request to provider failed: {e}") from e

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        if response.status_code != 200:
            raise APIResponseError(f"API request failed with status code {response.status_code}: {response.text}")

        try:
            data = response.json()
        except Exception as e:
            raise MalformedResponseError(f"Failed to parse JSON response: {response.text}") from e

        try:
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            input_tokens = usage.get("prompt_tokens", 0)
            output_tokens = usage.get("completion_tokens", 0)
            total_tokens = usage.get("total_tokens", 0)
        except (KeyError, IndexError, TypeError) as e:
            raise MalformedResponseError(f"Malformed response structure from provider: {data}") from e

        return ProviderResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            model=target_model,
            provider="openai-compatible"
        )


# -------------------------------------------------------------
# Factory Functions
# -------------------------------------------------------------
def get_provider(
    provider_name: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    default_model: Optional[str] = None,
    default_temperature: Optional[float] = None,
    default_max_tokens: Optional[int] = None,
) -> LLMProvider:
    provider_name_lower = provider_name.lower()
    if provider_name_lower == "mock":
        return MockLLMProvider(
            api_key=api_key,
            base_url=base_url,
            default_model=default_model or "mock-model",
            default_temperature=default_temperature if default_temperature is not None else 0.0,
            default_max_tokens=default_max_tokens or 1024,
        )
    elif provider_name_lower in ("openai-compatible", "openai"):
        return OpenAICompatibleProvider(
            api_key=api_key,
            base_url=base_url,
            default_model=default_model or "gpt-4o",
            default_temperature=default_temperature if default_temperature is not None else 0.0,
            default_max_tokens=default_max_tokens or 1024,
        )
    else:
        raise ValueError(f"Invalid provider name: {provider_name}. Supported: 'mock', 'openai-compatible', 'openai'")

def get_judge_provider() -> LLMProvider:
    return get_provider(
        provider_name=settings.JUDGE_PROVIDER,
        api_key=settings.JUDGE_API_KEY,
        base_url=settings.JUDGE_BASE_URL,
        default_model=settings.JUDGE_MODEL,
        default_temperature=settings.JUDGE_TEMPERATURE,
        default_max_tokens=settings.JUDGE_MAX_TOKENS,
    )

def get_generator_provider() -> LLMProvider:
    return get_provider(
        provider_name=settings.GENERATOR_PROVIDER,
        api_key=settings.GENERATOR_API_KEY,
        base_url=settings.GENERATOR_BASE_URL,
        default_model=settings.GENERATOR_MODEL,
        default_temperature=settings.GENERATOR_TEMPERATURE,
        default_max_tokens=settings.GENERATOR_MAX_TOKENS,
    )
