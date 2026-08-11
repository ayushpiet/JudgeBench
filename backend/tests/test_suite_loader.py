import pytest
from pathlib import Path
from app.services.suite_loader import load_suite

def test_successful_json_loading(tmp_path: Path):
    content = """{
      "suite_name": "Test Suite",
      "version": "1.0",
      "rubric": [
        {"name": "Accuracy", "definition": "Acc", "weight": 1.0}
      ],
      "cases": [
        {
          "id": "case_1",
          "input": "in",
          "system_prompt": "sys",
          "model_output": "out"
        }
      ]
    }"""
    file_path = tmp_path / "suite.json"
    file_path.write_text(content, encoding="utf-8")
    
    suite = load_suite(file_path)
    assert suite.suite_name == "Test Suite"
    assert len(suite.cases) == 1
    assert suite.cases[0].id == "case_1"

def test_successful_yaml_loading(tmp_path: Path):
    content = """
suite_name: "Test Suite YAML"
version: "1.0"
rubric:
  - name: "Accuracy"
    definition: "Acc"
    weight: 0.5
  - name: "Clarity"
    definition: "Clear"
    weight: 0.5
cases:
  - id: "case_1"
    input: "in"
    system_prompt: "sys"
    model_output: "out"
"""
    file_path = tmp_path / "suite.yaml"
    file_path.write_text(content, encoding="utf-8")
    
    suite = load_suite(file_path)
    assert suite.suite_name == "Test Suite YAML"
    assert len(suite.rubric) == 2
    assert len(suite.cases) == 1

def test_invalid_json(tmp_path: Path):
    content = "{invalid_json: 123"
    file_path = tmp_path / "suite.json"
    file_path.write_text(content, encoding="utf-8")
    
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_suite(file_path)

def test_invalid_yaml(tmp_path: Path):
    content = "rubric: \n  - name: [unclosed list"
    file_path = tmp_path / "suite.yaml"
    file_path.write_text(content, encoding="utf-8")
    
    with pytest.raises(ValueError, match="Malformed YAML"):
        load_suite(file_path)

def test_duplicate_ids(tmp_path: Path):
    content = """{
      "suite_name": "Test Suite",
      "version": "1.0",
      "rubric": [
        {"name": "Accuracy", "definition": "Acc", "weight": 1.0}
      ],
      "cases": [
        {
          "id": "case_1",
          "input": "in",
          "system_prompt": "sys",
          "model_output": "out"
        },
        {
          "id": "case_1",
          "input": "in2",
          "system_prompt": "sys",
          "model_output": "out2"
        }
      ]
    }"""
    file_path = tmp_path / "suite.json"
    file_path.write_text(content, encoding="utf-8")
    
    with pytest.raises(ValueError, match="Duplicate case IDs found"):
        load_suite(file_path)

def test_invalid_weights_negative(tmp_path: Path):
    content = """{
      "suite_name": "Test Suite",
      "version": "1.0",
      "rubric": [
        {"name": "Accuracy", "definition": "Acc", "weight": -0.5},
        {"name": "Clarity", "definition": "Clear", "weight": 1.5}
      ],
      "cases": [
        {
          "id": "case_1",
          "input": "in",
          "system_prompt": "sys",
          "model_output": "out"
        }
      ]
    }"""
    file_path = tmp_path / "suite.json"
    file_path.write_text(content, encoding="utf-8")
    
    with pytest.raises(ValueError, match="Weight cannot be negative|has a negative weight"):
        load_suite(file_path)

def test_invalid_weights_sum(tmp_path: Path):
    content = """{
      "suite_name": "Test Suite",
      "version": "1.0",
      "rubric": [
        {"name": "Accuracy", "definition": "Acc", "weight": 0.5},
        {"name": "Clarity", "definition": "Clear", "weight": 0.4}
      ],
      "cases": [
        {
          "id": "case_1",
          "input": "in",
          "system_prompt": "sys",
          "model_output": "out"
        }
      ]
    }"""
    file_path = tmp_path / "suite.json"
    file_path.write_text(content, encoding="utf-8")
    
    with pytest.raises(ValueError, match="weights must sum to 1.0"):
        load_suite(file_path)

def test_missing_required_field(tmp_path: Path):
    # missing cases
    content = """{
      "suite_name": "Test Suite",
      "version": "1.0",
      "rubric": [
        {"name": "Accuracy", "definition": "Acc", "weight": 1.0}
      ]
    }"""
    file_path = tmp_path / "suite.json"
    file_path.write_text(content, encoding="utf-8")
    
    with pytest.raises(ValueError, match="Suite cases list cannot be empty|Field 'cases'"):
        load_suite(file_path)
