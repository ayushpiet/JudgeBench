import pytest
from unittest.mock import patch, AsyncMock
import httpx
from app.core.config import settings
from app.services.provider import (
    MockLLMProvider,
    OpenAICompatibleProvider,
    get_provider,
    get_judge_provider,
    get_generator_provider,
    MissingAPIKeyError,
    APIResponseError,
    MalformedResponseError,
    TimeoutError,
    LLMProvider
)

@pytest.mark.asyncio
async def test_provider_interface():
    # 1. Interface validation & MockLLMProvider is subclass of LLMProvider
    provider = get_provider("mock")
    assert isinstance(provider, LLMProvider)
    assert isinstance(provider, MockLLMProvider)

@pytest.mark.asyncio
async def test_mock_provider_deterministic_output():
    # 2 & 3. Deterministic mock output configured via inputs
    expected_texts = ["response A", "response B"]
    provider = MockLLMProvider(responses=expected_texts, token_usage=(15, 25), latency_ms=120.0)

    # First call
    response_1 = await provider.generate("sys", "user")
    assert response_1.text == "response A"

    # Second call
    response_2 = await provider.generate("sys", "user")
    assert response_2.text == "response B"

    # Third call fallback
    response_3 = await provider.generate("sys", "user")
    assert "winner" in response_3.text

@pytest.mark.asyncio
async def test_response_normalization_and_token_metadata():
    # 4 & 5. Verify fields conform to response normalization
    provider = MockLLMProvider(token_usage=(15, 25), default_model="custom-mock")
    res = await provider.generate("sys", "user")

    assert res.provider == "mock"
    assert res.model == "custom-mock"
    assert res.input_tokens == 15
    assert res.output_tokens == 25
    assert res.total_tokens == 40
    assert isinstance(res.text, str)

@pytest.mark.asyncio
async def test_latency_measurement():
    # 6. Verify latency metrics are correctly captured
    provider = MockLLMProvider(latency_ms=99.5)
    res = await provider.generate("sys", "user")
    assert res.latency_ms == 99.5

def test_independent_configuration():
    # 7. Check that judge and generator configurations do not cross-talk
    settings.JUDGE_PROVIDER = "mock"
    settings.JUDGE_MODEL = "judge-gpt"
    settings.JUDGE_TEMPERATURE = 0.1
    settings.JUDGE_MAX_TOKENS = 500

    settings.GENERATOR_PROVIDER = "openai"
    settings.GENERATOR_MODEL = "gen-gpt"
    settings.GENERATOR_TEMPERATURE = 0.9
    settings.GENERATOR_MAX_TOKENS = 1500

    judge = get_judge_provider()
    gen = get_generator_provider()

    assert isinstance(judge, MockLLMProvider)
    assert judge.default_model == "judge-gpt"
    assert judge.default_temperature == 0.1
    assert judge.default_max_tokens == 500

    assert isinstance(gen, OpenAICompatibleProvider)
    assert gen.default_model == "gen-gpt"
    assert gen.default_temperature == 0.9
    assert gen.default_max_tokens == 1500

@pytest.mark.asyncio
async def test_missing_api_key():
    # 8. Check MissingAPIKeyError
    provider = OpenAICompatibleProvider(api_key=None)
    with pytest.raises(MissingAPIKeyError):
        await provider.generate("sys", "user")

@pytest.mark.asyncio
async def test_provider_api_error_handling():
    # 9. Verify API response failure wraps into APIResponseError
    mock_response = httpx.Response(status_code=400, text="Bad Request", request=httpx.Request("POST", "https://api.openai.com"))
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_response
        provider = OpenAICompatibleProvider(api_key="test-key")
        with pytest.raises(APIResponseError):
            await provider.generate("sys", "user")

@pytest.mark.asyncio
async def test_provider_malformed_response_handling():
    # 9. Verify invalid JSON or structure results in MalformedResponseError
    # Case A: Invalid JSON format
    mock_response_invalid_json = httpx.Response(status_code=200, content=b"this is not json", request=httpx.Request("POST", "https://api.openai.com"))
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_response_invalid_json
        provider = OpenAICompatibleProvider(api_key="test-key")
        with pytest.raises(MalformedResponseError):
            await provider.generate("sys", "user")

    # Case B: Correct JSON but missing required fields
    mock_response_missing_fields = httpx.Response(status_code=200, json={"error": "no choices field present"}, request=httpx.Request("POST", "https://api.openai.com"))
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_response_missing_fields
        provider = OpenAICompatibleProvider(api_key="test-key")
        with pytest.raises(MalformedResponseError):
            await provider.generate("sys", "user")

@pytest.mark.asyncio
async def test_provider_timeout_handling():
    # 9. Verify timeout raises TimeoutError
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.side_effect = httpx.TimeoutException("mocked timeout")
        provider = OpenAICompatibleProvider(api_key="test-key")
        with pytest.raises(TimeoutError):
            await provider.generate("sys", "user")
