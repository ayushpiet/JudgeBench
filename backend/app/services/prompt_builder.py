from typing import List, Optional
from app.schemas.test_case import TestCase, RubricCriterion

def build_judge_prompt(
    case: TestCase,
    candidate_a: str,
    candidate_b: str,
    rubric: Optional[List[RubricCriterion]] = None,
) -> str:
    """
    Constructs a structured LLM-as-a-Judge prompt based on the test case,
    the two candidate outputs, and the scoring rubric criteria.
    """
    # Fallback to case-level criteria if no global rubric is passed
    active_rubric = rubric if rubric is not None else case.criteria
    if not active_rubric:
        raise ValueError("Rubric criteria list cannot be empty for prompt construction.")

    # Format Rubric Section
    rubric_lines = []
    for i, criterion in enumerate(active_rubric, 1):
        rubric_lines.append(
            f"Criterion {i}: {criterion.name}\n"
            f"Definition: {criterion.definition}\n"
            f"Weight: {criterion.weight}\n"
            f"Score Range: {criterion.min_score} to {criterion.max_score}"
        )
    rubric_section = "\n\n".join(rubric_lines)

    # Optional sections
    system_prompt_section = ""
    if case.system_prompt.strip():
        system_prompt_section = f"System Prompt (given to the candidate models):\n{case.system_prompt.strip()}\n\n"

    expected_output_section = ""
    if case.expected_output and case.expected_output.strip():
        expected_output_section = f"Expected Output (Ground Truth reference):\n{case.expected_output.strip()}\n\n"

    # Assemble the final prompt
    prompt = f"""SYSTEM ROLE

You are an impartial evaluator. Your task is to evaluate the quality of two candidate responses (Candidate A and Candidate B) to a given user request.

TASK

User Input:
{case.input.strip()}

{system_prompt_section}{expected_output_section}CANDIDATE A

{candidate_a.strip()}

CANDIDATE B

{candidate_b.strip()}

RUBRIC

{rubric_section}

EVALUATION INSTRUCTIONS

1. Evaluate Candidate A and Candidate B independently based on the rubric above.
2. Judge correctness and accuracy before writing style.
3. Do not reward verbosity by itself. More detailed or longer responses are not automatically better.
4. Do not use confidence or assertiveness as evidence of correctness.
5. Do not let candidate order determine the winner. Be completely neutral to whether the response is named Candidate A or Candidate B.
6. Follow the supplied rubric. For each criterion, assign a score and provide a brief, evidence-based reason.
7. Give overall overall scores, the winner ("A", "B", or "TIE"), confidence, and your overall rationale.
8. Return ONLY a valid JSON object matching the required output schema. Do not include any pre-prose, post-prose, or explanation outside the JSON block.

OUTPUT SCHEMA

Your output must be a single JSON object conforming to the following structure:
{{
  "criteria": [
    {{
      "score_a": float,
      "score_b": float,
      "reason": "brief reason for score"
    }}
  ],
  "overall_score_a": float,
  "overall_score_b": float,
  "winner": "A" | "B" | "TIE",
  "confidence": float (between 0.0 and 1.0),
  "rationale": "overall explanation of the verdict"
}}"""

    return prompt
