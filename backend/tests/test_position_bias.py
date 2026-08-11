import pytest
from app.services.position_bias import PositionBiasExperiment

def test_calculate_bias_metrics_no_flips():
    # 2 cases, both have agreement (no flips)
    run1 = {
        "per_case_verdicts": [
            {"case_id": "c1", "actual_winner": "model_a", "score_a_actual": 9.0, "score_b_actual": 6.0},
            {"case_id": "c2", "actual_winner": "model_b", "score_a_actual": 4.0, "score_b_actual": 8.0}
        ]
    }
    run2 = {
        "per_case_verdicts": [
            {"case_id": "c1", "actual_winner": "model_a", "score_a_actual": 9.0, "score_b_actual": 6.0},
            {"case_id": "c2", "actual_winner": "model_b", "score_a_actual": 4.0, "score_b_actual": 8.0}
        ]
    }

    experiment = PositionBiasExperiment()
    metrics = experiment.calculate_bias_metrics(run1, run2)
    
    assert metrics["total_pairs"] == 2
    assert metrics["flip_count"] == 0
    assert metrics["flip_rate"] == 0.0
    assert metrics["agreement_rate"] == 1.0
    
    c1_details = next(p for p in metrics["pairs_details"] if p["case_id"] == "c1")
    assert c1_details["actual_candidate_winner"] == "model_a"
    assert c1_details["is_flip"] is False

def test_calculate_bias_metrics_with_flips():
    # 2 cases, c1 agrees, c2 flips (disagrees)
    run1 = {
        "per_case_verdicts": [
            {"case_id": "c1", "actual_winner": "model_a", "score_a_actual": 9.0, "score_b_actual": 6.0},
            {"case_id": "c2", "actual_winner": "model_a", "score_a_actual": 8.5, "score_b_actual": 5.0}
        ]
    }
    run2 = {
        "per_case_verdicts": [
            {"case_id": "c1", "actual_winner": "model_a", "score_a_actual": 9.0, "score_b_actual": 6.0},
            {"case_id": "c2", "actual_winner": "model_b", "score_a_actual": 4.0, "score_b_actual": 9.0}
        ]
    }

    experiment = PositionBiasExperiment()
    metrics = experiment.calculate_bias_metrics(run1, run2)
    
    assert metrics["total_pairs"] == 2
    assert metrics["flip_count"] == 1
    assert metrics["flip_rate"] == 0.5
    assert metrics["agreement_rate"] == 0.5
    
    c2_details = next(p for p in metrics["pairs_details"] if p["case_id"] == "c2")
    assert c2_details["is_flip"] is True
    # Average score for c2:
    # Model A: (8.5 + 4.0)/2 = 6.25
    # Model B: (5.0 + 9.0)/2 = 7.00
    # Model B has higher average, so consensus winner is model_b
    assert c2_details["actual_candidate_winner"] == "model_b"
