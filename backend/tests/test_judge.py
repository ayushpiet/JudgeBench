import pytest
from app.schemas.test_case import TestCase, RubricCriterion
from app.services.provider import MockLLMProvider
from app.services.judge import JudgeService, JudgeResult

@pytest.fixture
def sample_case():
    return TestCase(
        id="case_001",
        input="Write a python binary search.",
        system_prompt="",
        model_output="def search(): pass",
        expected_output="def binary_search(): pass",
        criteria=[
            RubricCriterion(name="Accuracy", definition="Matches spec.", weight=1.0)
        ]
    )

# A helper representing a standard valid JSON response matching StructuredVerdict
VALID_VERDICT_JSON = """{
  "criteria": [
    {"name": "Accuracy", "score_a": 8.0, "score_b": 8.0, "reason": "Correct"}
  ],
  "overall_score_a": 8.0,
  "overall_score_b": 8.0,
  "winner": "TIE",
  "confidence": 1.0,
  "rationale": "Perfect"
}"""

INVALID_SCHEMA_JSON = """{
  "criteria": [],
  "overall_score_a": 8.0,
  "overall_score_b": 8.0,
  "winner": "TIE",
  "confidence": 1.5,
  "rationale": "Invalid confidence"
}"""

MALFORMED_JSON = "{malformed JSON text"

@pytest.mark.asyncio
async def test_first_attempt_succeeds(sample_case):
    # Case 1: First attempt succeeds with valid JSON
    provider = MockLLMProvider(
        responses=[VALID_VERDICT_JSON],
        token_usage=(10, 20),
        latency_ms=100.0
    )
    service = JudgeService(provider=provider)

    result = await service.evaluate_case(sample_case, "A", "B")
    
    assert result.status == "success"
    assert result.retry_count == 0
    assert result.verdict is not None
    assert result.verdict.winner == "TIE"
    assert result.input_tokens == 10
    assert result.output_tokens == 20
    assert result.latency_ms == 100.0
    assert result.original_raw_response is None
    assert result.first_attempt_error is None

@pytest.mark.asyncio
async def test_first_fails_retry_succeeds_malformed_json(sample_case):
    # Case 2 & 4: First attempt fails with malformed JSON, retry succeeds
    provider = MockLLMProvider(
        responses=[MALFORMED_JSON, VALID_VERDICT_JSON],
        token_usage=(10, 20),
        latency_ms=100.0
    )
    service = JudgeService(provider=provider)

    result = await service.evaluate_case(sample_case, "A", "B")

    assert result.status == "success"
    assert result.retry_count == 1
    assert result.verdict is not None
    assert result.verdict.winner == "TIE"
    # Token count & latency should accumulate for both runs
    assert result.input_tokens == 20
    assert result.output_tokens == 40
    assert result.latency_ms == 200.0
    
    # Audit Trail checks
    assert result.original_raw_response == MALFORMED_JSON
    assert "Failed to locate JSON" in result.first_attempt_error
    assert result.retry_prompt is not None
    assert "Error details:" in result.retry_prompt
    assert result.raw_response == VALID_VERDICT_JSON

@pytest.mark.asyncio
async def test_first_fails_retry_succeeds_invalid_schema(sample_case):
    # Case 5: First fails with invalid schema (validation error), retry succeeds
    provider = MockLLMProvider(
        responses=[INVALID_SCHEMA_JSON, VALID_VERDICT_JSON],
        token_usage=(10, 20),
        latency_ms=100.0
    )
    service = JudgeService(provider=provider)

    result = await service.evaluate_case(sample_case, "A", "B")

    assert result.status == "success"
    assert result.retry_count == 1
    assert result.verdict is not None
    assert result.verdict.winner == "TIE"
    assert result.original_raw_response == INVALID_SCHEMA_JSON
    assert "Validation failed" in result.first_attempt_error

@pytest.mark.asyncio
async def test_both_fail_malformed_json(sample_case):
    # Case 3: Both attempts fail with malformed JSON
    provider = MockLLMProvider(
        responses=[MALFORMED_JSON, "{still malformed"],
        token_usage=(10, 20),
        latency_ms=100.0
    )
    service = JudgeService(provider=provider)

    result = await service.evaluate_case(sample_case, "A", "B")

    assert result.status == "failed"
    assert result.retry_count == 1
    assert result.verdict is None
    assert "Retry parsing/provider failure" in result.error
    assert result.original_raw_response == MALFORMED_JSON
    assert result.raw_response == "{still malformed"
    assert result.input_tokens == 20
