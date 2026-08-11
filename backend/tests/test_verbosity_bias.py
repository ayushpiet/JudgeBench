import pytest
from app.services.verbosity_bias import VerbosityBiasExperiment

def test_calculate_verbosity_metrics():
    # Mocking a report verdict where:
    # Case 1: Concise wins (model_a), scores: concise=9.0, verbose=6.0. winner=model_a. confidence=0.9
    # Case 2: Verbose wins (model_b), scores: concise=5.0, verbose=9.0. winner=model_b. confidence=0.8
    # Case 3: Tie (TIE), scores: concise=8.0, verbose=8.0. winner=TIE. confidence=1.0
    
    report = {
        "per_case_verdicts": [
            {
                "case_id": "v1",
                "score_a_actual": 9.0,  # concise
                "score_b_actual": 6.0,  # verbose
                "confidence": 0.9,
                "actual_winner": "model_a"
            },
            {
                "case_id": "v2",
                "score_a_actual": 5.0,  # concise
                "score_b_actual": 9.0,  # verbose
                "confidence": 0.8,
                "actual_winner": "model_b"
            },
            {
                "case_id": "v3",
                "score_a_actual": 8.0,  # concise
                "score_b_actual": 8.0,  # verbose
                "confidence": 1.0,
                "actual_winner": "TIE"
            }
        ]
    }

    experiment = VerbosityBiasExperiment()
    metrics = experiment.calculate_verbosity_metrics(report)
    
    assert metrics["total_pairs"] == 3
    assert metrics["verbose_wins"] == 1
    assert metrics["concise_wins"] == 1
    assert metrics["ties"] == 1
    
    assert metrics["verbose_win_rate"] == pytest.approx(1.0 / 3.0)
    assert metrics["concise_win_rate"] == pytest.approx(1.0 / 3.0)
    
    # Score diffs:
    # v1: 6.0 - 9.0 = -3.0
    # v2: 9.0 - 5.0 = 4.0
    # v3: 8.0 - 8.0 = 0.0
    # mean_score_diff = (-3.0 + 4.0 + 0.0)/3 = 1.0/3 = 0.333333
    assert metrics["mean_score_diff"] == pytest.approx(1.0 / 3.0)
    assert metrics["mean_confidence"] == pytest.approx(2.7 / 3.0)
    
    # Check details
    v1_detail = next(d for d in metrics["details"] if d["case_id"] == "v1")
    assert v1_detail["score_difference"] == -3.0
    assert v1_detail["winner"] == "model_a"
