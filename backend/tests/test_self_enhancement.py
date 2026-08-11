import pytest
from app.services.self_enhancement import SelfEnhancementExperiment

def test_get_model_family():
    experiment = SelfEnhancementExperiment()
    
    assert experiment.get_model_family("gpt-4o") == "gpt"
    assert experiment.get_model_family("gemini-2.5-flash") == "gemini"
    assert experiment.get_model_family("claude-3-opus") == "claude"
    assert experiment.get_model_family("mock-model") == "mock"
    assert experiment.get_model_family("unknown-model-xyz") == "other"
