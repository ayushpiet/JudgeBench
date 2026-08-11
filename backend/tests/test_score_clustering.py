import pytest
from app.services.score_clustering import ScoreClusteringExperiment

def test_calculate_distribution_stats():
    # Test 1: Empty scores list
    experiment = ScoreClusteringExperiment()
    empty_stats = experiment.calculate_distribution_stats([])
    assert empty_stats["mean"] == 0.0
    assert empty_stats["std_dev"] == 0.0
    assert empty_stats["is_clustered"] is False

    # Test 2: Distributed scores: [2.0, 5.0, 8.0, 10.0]
    scores = [2.0, 5.0, 8.0, 10.0]
    stats = experiment.calculate_distribution_stats(scores)
    
    # mean = (2+5+8+10)/4 = 25/4 = 6.25
    assert stats["mean"] == pytest.approx(6.25)
    assert stats["min"] == 2.0
    assert stats["max"] == 10.0
    assert len(stats["unique_scores"]) == 4
    
    # variance = ((2-6.25)**2 + (5-6.25)**2 + (8-6.25)**2 + (10-6.25)**2) / 4
    # = (18.0625 + 1.5625 + 3.0625 + 14.0625) / 4
    # = 36.75 / 4 = 9.1875
    # std_dev = sqrt(9.1875) = 3.0310889
    assert stats["std_dev"] == pytest.approx(3.0310889)
    assert stats["is_clustered"] is False

    # Test 3: Highly clustered scores: [8.0, 8.0, 8.0, 8.0]
    clustered_scores = [8.0, 8.0, 8.0, 8.0]
    clustered_stats = experiment.calculate_distribution_stats(clustered_scores)
    assert clustered_stats["mean"] == 8.0
    assert clustered_stats["std_dev"] == 0.0
    assert clustered_stats["is_clustered"] is True
