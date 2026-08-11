import pytest
from app.schemas.test_case import TestSuite, TestCase, RubricCriterion
from app.services.provider import MockLLMProvider
from app.services.judge import JudgeService
from app.services.evaluator import EvaluationEngine

@pytest.fixture
def mock_suite():
    return TestSuite(
        suite_name="Binary Search Eval Suite",
        version="1.0.0",
        rubric=[
            RubricCriterion(name="Accuracy", definition="Matches ground truth.", weight=1.0)
        ],
        cases=[
            TestCase(
                id="case_001",
                input="Write a binary search.",
                system_prompt="",
                model_output="def search(): pass",
                expected_output="def binary_search(): pass",
                criteria=[]
            ),
            TestCase(
                id="case_002",
                input="Write a bubble sort.",
                system_prompt="",
                model_output="def sort(): pass",
                expected_output="def bubble_sort(): pass",
                criteria=[]
            )
        ]
    )

# Structured Verdict payloads matching output schema
A_WIN_VERDICT = """{
  "criteria": [{"name": "Accuracy", "score_a": 9.0, "score_b": 6.0, "reason": "A matches perfectly."}],
  "overall_score_a": 9.0,
  "overall_score_b": 6.0,
  "winner": "A",
  "confidence": 0.9,
  "rationale": "A won."
}"""

B_WIN_VERDICT = """{
  "criteria": [{"name": "Accuracy", "score_a": 4.0, "score_b": 9.5, "reason": "B is correct."}],
  "overall_score_a": 4.0,
  "overall_score_b": 9.5,
  "winner": "B",
  "confidence": 0.8,
  "rationale": "B won."
}"""

TIE_VERDICT = """{
  "criteria": [{"name": "Accuracy", "score_a": 8.0, "score_b": 8.0, "reason": "Equal."}],
  "overall_score_a": 8.0,
  "overall_score_b": 8.0,
  "winner": "TIE",
  "confidence": 1.0,
  "rationale": "Both tied."
}"""

@pytest.mark.asyncio
async def test_single_case_evaluation():
    suite = TestSuite(
        suite_name="Single Suite",
        version="1.0.0",
        rubric=[RubricCriterion(name="Accuracy", definition="Accurate", weight=1.0)],
        cases=[
            TestCase(id="c1", input="in", system_prompt="", model_output="A", expected_output="B")
        ]
    )
    provider = MockLLMProvider(responses=[A_WIN_VERDICT])
    engine = EvaluationEngine(judge_service=JudgeService(provider=provider))
    
    report = await engine.evaluate_suite(suite)
    assert report["case_count"] == 1
    assert report["successful_cases"] == 1
    assert report["aggregate_metrics"]["model_a_wins"] == 1
    assert report["aggregate_metrics"]["model_a_win_rate"] == 1.0

@pytest.mark.asyncio
async def test_multiple_cases_metrics(mock_suite):
    provider = MockLLMProvider(responses=[A_WIN_VERDICT, B_WIN_VERDICT])
    engine = EvaluationEngine(judge_service=JudgeService(provider=provider))
    
    report = await engine.evaluate_suite(mock_suite)
    
    assert report["case_count"] == 2
    assert report["successful_cases"] == 2
    
    metrics = report["aggregate_metrics"]
    assert metrics["model_a_wins"] == 1
    assert metrics["model_b_wins"] == 1
    assert metrics["ties"] == 0
    assert metrics["model_a_win_rate"] == 0.5
    assert metrics["model_b_win_rate"] == 0.5
    assert metrics["tie_rate"] == 0.0
    
    assert metrics["mean_score_a"] == pytest.approx(6.5)
    assert metrics["mean_score_b"] == pytest.approx(7.75)
    assert metrics["mean_confidence"] == pytest.approx(0.85)
    
    assert report["suite_name"] == "Binary Search Eval Suite"
    assert report["configuration"]["reverse_order"] is False

@pytest.mark.asyncio
async def test_tie_evaluation(mock_suite):
    provider = MockLLMProvider(responses=[TIE_VERDICT, TIE_VERDICT])
    engine = EvaluationEngine(judge_service=JudgeService(provider=provider))
    
    report = await engine.evaluate_suite(mock_suite)
    
    metrics = report["aggregate_metrics"]
    assert metrics["model_a_wins"] == 0
    assert metrics["model_b_wins"] == 0
    assert metrics["ties"] == 2
    assert metrics["tie_rate"] == 1.0

@pytest.mark.asyncio
async def test_reverse_order_preserves_identity(mock_suite):
    provider = MockLLMProvider(responses=[A_WIN_VERDICT, B_WIN_VERDICT])
    engine = EvaluationEngine(judge_service=JudgeService(provider=provider))
    
    report = await engine.evaluate_suite(mock_suite, reverse_order=True)
    
    metrics = report["aggregate_metrics"]
    assert metrics["model_a_wins"] == 1
    assert metrics["model_b_wins"] == 1
    
    case1_res = report["per_case_verdicts"][0]
    assert case1_res["display_position_a"] == "model_b"
    assert case1_res["display_position_b"] == "model_a"
    assert case1_res["raw_winner"] == "A"
    assert case1_res["actual_winner"] == "model_b"
    assert case1_res["score_a_actual"] == 6.0
    assert case1_res["score_b_actual"] == 9.0
    
    candidates = case1_res["display_candidates"]
    assert len(candidates) == 2
    b_cand = next(c for c in candidates if c["candidate_id"] == "model_b")
    assert b_cand["display_position"] == "A"
    a_cand = next(c for c in candidates if c["candidate_id"] == "model_a")
    assert a_cand["display_position"] == "B"
