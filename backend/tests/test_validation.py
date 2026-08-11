import pytest
from app.services.validation import JudgeValidationService

def test_perfect_agreement():
    service = JudgeValidationService()
    gold = ["A", "B", "TIE", "A"]
    judge = ["A", "B", "TIE", "A"]
    
    metrics = service.calculate_agreement_metrics(gold, judge)
    assert metrics["exact_agreement_rate"] == 1.0
    assert metrics["per_class_agreement"]["A"] == 1.0
    assert metrics["per_class_agreement"]["B"] == 1.0
    assert metrics["per_class_agreement"]["TIE"] == 1.0
    assert metrics["confusion_matrix"]["A"]["A"] == 2
    assert metrics["confusion_matrix"]["B"]["B"] == 1
    assert metrics["confusion_matrix"]["TIE"]["TIE"] == 1

def test_disagreement():
    service = JudgeValidationService()
    gold = ["A", "B", "TIE", "A"]
    judge = ["B", "A", "TIE", "A"]
    
    metrics = service.calculate_agreement_metrics(gold, judge)
    assert metrics["exact_agreement_rate"] == 0.5
    assert metrics["per_class_agreement"]["TIE"] == 1.0
    assert metrics["per_class_agreement"]["A"] == 0.5
    assert metrics["per_class_agreement"]["B"] == 0.0
    assert metrics["confusion_matrix"]["A"]["B"] == 1

def test_kappa_perfect():
    service = JudgeValidationService()
    gold = ["A", "B", "TIE", "A"]
    judge = ["A", "B", "TIE", "A"]
    kappa = service.calculate_cohens_kappa(gold, judge)
    assert kappa == pytest.approx(1.0)

def test_kappa_random():
    service = JudgeValidationService()
    # gold: [A, B, TIE, A]  (A: 2, B: 1, TIE: 1)
    # judge: [B, A, TIE, A] (A: 1, B: 2, TIE: 1)
    # observed agreements: 2/4 = 0.5
    # expected agreements: (2/4 * 1/4) + (1/4 * 2/4) + (1/4 * 1/4) = 5/16 = 0.3125
    # Kappa = (0.5 - 0.3125) / (1 - 0.3125) = 0.1875 / 0.6875 = 3/11 = 0.272727
    gold = ["A", "B", "TIE", "A"]
    judge = ["B", "A", "TIE", "A"]
    kappa = service.calculate_cohens_kappa(gold, judge)
    assert kappa == pytest.approx(0.2)

@pytest.mark.asyncio
async def test_retest_consistency():
    from app.schemas.test_case import TestSuite, TestCase, RubricCriterion
    from app.services.provider import MockLLMProvider
    
    suite = TestSuite(
        suite_name="Retest Suite",
        version="1.0",
        rubric=[RubricCriterion(name="Accuracy", definition="accurate", weight=1.0)],
        cases=[
            TestCase(id="c1", input="in", system_prompt="", model_output="A", expected_output="B")
        ]
    )
    provider = MockLLMProvider(
        responses=[
            '{"criteria": [], "overall_score_a": 5.0, "overall_score_b": 9.0, "winner": "B", "confidence": 0.9, "rationale": "ok"}',
            '{"criteria": [], "overall_score_a": 5.0, "overall_score_b": 9.0, "winner": "B", "confidence": 0.9, "rationale": "ok"}',
            '{"criteria": [], "overall_score_a": 5.0, "overall_score_b": 9.0, "winner": "B", "confidence": 0.9, "rationale": "ok"}'
        ]
    )
    service = JudgeValidationService(provider=provider)
    stats = await service.run_test_retest(suite, runs=3)
    
    assert stats["winner_consistency_rate"] == 1.0
    assert stats["exact_verdict_consistency_rate"] == 1.0
    assert stats["mean_score_variance_a"] == 0.0
    assert stats["mean_score_variance_b"] == 0.0
    assert stats["flip_rate"] == 0.0
