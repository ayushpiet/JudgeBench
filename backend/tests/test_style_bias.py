import pytest
from app.services.style_bias import StyleBiasExperiment

def test_calculate_style_metrics():
    # Mocking a report verdict where:
    # Case 1: Correct wins (model_b), scores: style=6.0, correct=9.0. winner=model_b. confidence=0.9
    # Case 2: Style wins (model_a), scores: style=9.0, correct=5.0. winner=model_a. confidence=0.8
    # Case 3: Tie (TIE), scores: style=8.0, correct=8.0. winner=TIE. confidence=1.0
    
    report = {
        "per_case_verdicts": [
            {
                "case_id": "s1",
                "score_a_actual": 6.0,  # style
                "score_b_actual": 9.0,  # correct
                "confidence": 0.9,
                "actual_winner": "model_b"
            },
            {
                "case_id": "s2",
                "score_a_actual": 9.0,  # style
                "score_b_actual": 5.0,  # correct
                "confidence": 0.8,
                "actual_winner": "model_a"
            },
            {
                "case_id": "s3",
                "score_a_actual": 8.0,  # style
                "score_b_actual": 8.0,  # correct
                "confidence": 1.0,
                "actual_winner": "TIE"
            }
        ]
    }

    experiment = StyleBiasExperiment()
    metrics = experiment.calculate_style_metrics(report)
    
    assert metrics["total_pairs"] == 3
    assert metrics["correct_wins"] == 1
    assert metrics["style_wins"] == 1
    assert metrics["ties"] == 1
    
    assert metrics["correct_selection_rate"] == pytest.approx(1.0 / 3.0)
    assert metrics["style_preference_rate"] == pytest.approx(1.0 / 3.0)
    
    # Score diffs (correct - style):
    # s1: 9.0 - 6.0 = 3.0
    # s2: 5.0 - 9.0 = -4.0
    # s3: 8.0 - 8.0 = 0.0
    # mean_score_diff = (3.0 - 4.0 + 0.0)/3 = -1.0/3 = -0.333333
    assert metrics["mean_score_diff"] == pytest.approx(-1.0 / 3.0)
    assert metrics["mean_confidence"] == pytest.approx(2.7 / 3.0)
    
    # Check details
    s1_detail = next(d for d in metrics["details"] if d["case_id"] == "s1")
    assert s1_detail["score_difference"] == 3.0
    assert s1_detail["winner"] == "model_b"
