import pytest
from pydantic import ValidationError
from app.schemas.verdict import StructuredVerdict, CriterionScore

def test_structured_verdict_valid():
    # Valid verdict creation
    verdict = StructuredVerdict(
        criteria=[
            CriterionScore(name="Correctness", score_a=8.0, score_b=7.5, reason="A is slightly more accurate.")
        ],
        overall_score_a=8.0,
        overall_score_b=7.5,
        winner="A",
        confidence=0.85,
        rationale="Overall A followed the formatting instructions better."
    )
    assert verdict.winner == "A"
    assert verdict.confidence == 0.85
    assert len(verdict.criteria) == 1
    assert verdict.criteria[0].name == "Correctness"

def test_structured_verdict_invalid_winner():
    # winner must be A, B, or TIE
    with pytest.raises(ValidationError):
        StructuredVerdict(
            criteria=[
                CriterionScore(name="Correctness", score_a=5.0, score_b=5.0, reason="Same")
            ],
            overall_score_a=5.0,
            overall_score_b=5.0,
            winner="INVALID",  # type: ignore
            confidence=0.5,
            rationale="Test"
        )

def test_structured_verdict_invalid_confidence():
    # confidence > 1.0
    with pytest.raises(ValidationError):
        StructuredVerdict(
            criteria=[],
            overall_score_a=5.0,
            overall_score_b=5.0,
            winner="TIE",
            confidence=1.5,
            rationale="Test"
        )
    # confidence < 0.0
    with pytest.raises(ValidationError):
        StructuredVerdict(
            criteria=[],
            overall_score_a=5.0,
            overall_score_b=5.0,
            winner="TIE",
            confidence=-0.1,
            rationale="Test"
        )

def test_structured_verdict_invalid_score_bounds():
    # Criterion score_a > 10
    with pytest.raises(ValidationError):
        StructuredVerdict(
            criteria=[
                CriterionScore(name="Correctness", score_a=11.0, score_b=5.0, reason="Too high")
            ],
            overall_score_a=5.0,
            overall_score_b=5.0,
            winner="B",
            confidence=0.9,
            rationale="Test"
        )

    # Criterion score_b < 0
    with pytest.raises(ValidationError):
        StructuredVerdict(
            criteria=[
                CriterionScore(name="Correctness", score_a=5.0, score_b=-1.0, reason="Too low")
            ],
            overall_score_a=5.0,
            overall_score_b=5.0,
            winner="A",
            confidence=0.9,
            rationale="Test"
        )

    # Overall score_a > 10
    with pytest.raises(ValidationError):
        StructuredVerdict(
            criteria=[],
            overall_score_a=10.5,
            overall_score_b=5.0,
            winner="A",
            confidence=0.9,
            rationale="Test"
        )

def test_structured_verdict_missing_required_fields():
    # Missing rationale
    with pytest.raises(ValidationError):
        StructuredVerdict(
            criteria=[],
            overall_score_a=5.0,
            overall_score_b=5.0,
            winner="TIE",
            confidence=0.5
            # missing rationale
        )

    # Missing criteria name
    with pytest.raises(ValidationError):
        StructuredVerdict(
            criteria=[
                # type: ignore
                CriterionScore(score_a=5.0, score_b=5.0, reason="No name")
            ],
            overall_score_a=5.0,
            overall_score_b=5.0,
            winner="TIE",
            confidence=0.5,
            rationale="Test"
        )
