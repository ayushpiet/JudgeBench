import pytest
from app.schemas.test_case import TestCase, RubricCriterion
from app.services.prompt_builder import build_judge_prompt

@pytest.fixture
def sample_test_case():
    return TestCase(
        id="case_001",
        input="Write a binary search algorithm.",
        system_prompt="You are a senior developer.",
        model_output="def binary_search()...",
        expected_output="Binary search code that splits arrays in halves.",
        criteria=[
            RubricCriterion(name="Correctness", definition="Is it correct?", weight=0.6),
            RubricCriterion(name="Complexity", definition="Is it O(log n)?", weight=0.4)
        ]
    )

def test_prompt_contains_required_fields(sample_test_case):
    candidate_a = "Candidate A code"
    candidate_b = "Candidate B code"
    prompt = build_judge_prompt(sample_test_case, candidate_a, candidate_b)
    
    # 1. Contains user input
    assert sample_test_case.input in prompt
    # 2. Contains candidate A
    assert candidate_a in prompt
    # 3. Contains candidate B
    assert candidate_b in prompt
    # 4. Contains rubric
    assert "Correctness" in prompt
    assert "Complexity" in prompt
    assert "Is it O(log n)?" in prompt
    # 5. Expected output handling
    assert sample_test_case.expected_output in prompt
    # 6. System prompt handling
    assert sample_test_case.system_prompt in prompt
    # 7. Contains output schema instructions
    assert "OUTPUT SCHEMA" in prompt
    assert '"winner": "A" | "B" | "TIE"' in prompt

def test_expected_output_optional(sample_test_case):
    # If expected output is None or empty, it should not appear in the prompt
    sample_test_case.expected_output = None
    prompt = build_judge_prompt(sample_test_case, "A", "B")
    assert "Expected Output" not in prompt

def test_system_prompt_optional(sample_test_case):
    # If system prompt is empty, it should not appear in the prompt
    sample_test_case.system_prompt = ""
    prompt = build_judge_prompt(sample_test_case, "A", "B")
    assert "System Prompt" not in prompt

def test_order_neutrality(sample_test_case):
    # Reversing candidate A and B should ONLY swap their values, not instructions or other elements
    prompt_ab = build_judge_prompt(sample_test_case, "Candidate A output", "Candidate B output")
    prompt_ba = build_judge_prompt(sample_test_case, "Candidate B output", "Candidate A output")
    
    # Assert they are not identical
    assert prompt_ab != prompt_ba
    
    # Swapping the values back in prompt_ab text should make it identical to prompt_ba
    # (Checking that the templates are equivalent other than the text parameters)
    swapped_ab = (
        prompt_ab.replace("Candidate A output", "TEMP_HOLDER_A")
        .replace("Candidate B output", "Candidate A output")
        .replace("TEMP_HOLDER_A", "Candidate B output")
    )
    assert swapped_ab == prompt_ba
