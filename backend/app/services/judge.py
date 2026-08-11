from datetime import datetime, timezone
import uuid
from typing import Optional, List
from pydantic import BaseModel, Field
from app.schemas.test_case import TestCase, RubricCriterion
from app.schemas.verdict import StructuredVerdict
from app.services.prompt_builder import build_judge_prompt
from app.services.provider import LLMProvider, get_judge_provider
from app.services.verdict_parser import parse_verdict

class JudgeResult(BaseModel):
    evaluation_id: str
    case_id: str
    candidate_a: str
    candidate_b: str
    judge_provider: str
    judge_model: str
    prompt: str  # Original prompt
    raw_response: Optional[str] = None  # Final raw response (after possible retry)
    verdict: Optional[StructuredVerdict] = None  # Final parsed structured verdict
    original_raw_response: Optional[str] = None  # Raw response from first attempt (if retried)
    first_attempt_error: Optional[str] = None  # Parser error from first attempt (if retried)
    retry_prompt: Optional[str] = None  # Prompt used for retry (if retried)
    retry_raw_response: Optional[str] = None  # Raw response from retry (if retried)
    retry_count: int = 0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    latency_ms: Optional[float] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: str  # "success" or "failed"
    error: Optional[str] = None  # Final error message if failed

class JudgeService:
    def __init__(self, provider: Optional[LLMProvider] = None):
        # Defaults to the configured LLM provider from settings
        self.provider = provider or get_judge_provider()

    async def evaluate_case(
        self,
        case: TestCase,
        candidate_a: str,
        candidate_b: str,
        rubric: Optional[List[RubricCriterion]] = None,
    ) -> JudgeResult:
        """
        Runs evaluation on a single test case. 
        Implements a retry and repair mechanism if parsing of the first response fails.
        """
        evaluation_id = str(uuid.uuid4())
        prompt = ""

        # Default configuration settings
        default_model = getattr(self.provider, "default_model", "unknown") or "unknown"
        provider_class = self.provider.__class__.__name__
        default_provider = "mock" if "Mock" in provider_class else "openai-compatible"

        try:
            # 1. Build original prompt
            prompt = build_judge_prompt(case, candidate_a, candidate_b, rubric=rubric)
        except Exception as e:
            return JudgeResult(
                evaluation_id=evaluation_id,
                case_id=case.id,
                candidate_a=candidate_a,
                candidate_b=candidate_b,
                judge_provider=default_provider,
                judge_model=default_model,
                prompt="",
                status="failed",
                error=f"Failed to construct judge prompt: {e}"
            )

        original_raw = None
        first_err = None
        retry_prompt = None
        retry_raw = None
        retry_count = 0
        final_raw = None
        final_verdict = None
        final_err = None
        status = "failed"

        input_toks = 0
        output_toks = 0
        total_toks = 0
        latency = 0.0

        # Attempt 1: Initial LLM Generation
        try:
            response = await self.provider.generate(
                system_prompt="You are an impartial evaluator.",
                user_prompt=prompt
            )
            final_raw = response.text
            original_raw = response.text
            input_toks += response.input_tokens
            output_toks += response.output_tokens
            total_toks += response.total_tokens
            latency += response.latency_ms
            default_model = response.model
            default_provider = response.provider

            # Try parsing the raw text
            final_verdict = parse_verdict(final_raw)
            status = "success"

        except Exception as e:
            first_err = str(e)
            
            # If the provider call itself failed (no response content), we cannot retry format repair.
            if final_raw is None:
                final_err = f"First attempt provider connection failure: {e}"
            else:
                # Parsing failed but we received text -> trigger retry / repair flow
                retry_count = 1
                
                retry_prompt = f"""Your previous response was invalid. It could not be parsed as a valid JSON object matching the required schema.

Error details:
{first_err}

Your previous output:
{final_raw}

Please re-evaluate the candidates and return ONLY a valid JSON object matching the required output schema. Do not include any explanation or additional text outside the JSON block.

OUTPUT SCHEMA:
{{
  "criteria": [
    {{
      "name": "string",
      "score_a": float,
      "score_b": float,
      "reason": "string"
    }}
  ],
  "overall_score_a": float,
  "overall_score_b": float,
  "winner": "A" | "B" | "TIE",
  "confidence": float,
  "rationale": "string"
}}"""

                # Attempt 2: LLM Format Repair call
                try:
                    retry_response = await self.provider.generate(
                        system_prompt="You are an impartial evaluator. Correct your output format.",
                        user_prompt=retry_prompt
                    )
                    retry_raw = retry_response.text
                    final_raw = retry_response.text  # Update final raw with retry output
                    input_toks += retry_response.input_tokens
                    output_toks += retry_response.output_tokens
                    total_toks += retry_response.total_tokens
                    latency += retry_response.latency_ms

                    # Try parsing the repaired response
                    final_verdict = parse_verdict(final_raw)
                    status = "success"
                except Exception as retry_e:
                    final_err = f"Retry parsing/provider failure: {retry_e}"

        return JudgeResult(
            evaluation_id=evaluation_id,
            case_id=case.id,
            candidate_a=candidate_a,
            candidate_b=candidate_b,
            judge_provider=default_provider,
            judge_model=default_model,
            prompt=prompt,
            raw_response=final_raw,
            verdict=final_verdict,
            original_raw_response=original_raw if retry_count > 0 else None,
            first_attempt_error=first_err if retry_count > 0 else None,
            retry_prompt=retry_prompt,
            retry_raw_response=retry_raw,
            retry_count=retry_count,
            input_tokens=input_toks if input_toks > 0 else None,
            output_tokens=output_toks if output_toks > 0 else None,
            total_tokens=total_toks if total_toks > 0 else None,
            latency_ms=latency if latency > 0.0 else None,
            status=status,
            error=final_err
        )
