import pytest
import json
import csv
from pathlib import Path
from app.services.report_generator import ReportGenerator

def test_calculate_cost():
    generator = ReportGenerator(token_costs={
        "test-model": {"input_per_million": 1.0, "output_per_million": 2.0}
    })
    
    cost = generator.calculate_cost("test-model", 500000, 250000)
    # 0.5M input * $1.0 = $0.50
    # 0.25M output * $2.0 = $0.50
    # total = $1.00
    assert cost == pytest.approx(1.00)

def test_generate_report_from_experiment(tmp_path):
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    
    summary_data = {"test_metric": 42}
    baseline_data = {
        "report": {
            "configuration": {
                "judge_model": "test-model",
                "judge_provider": "test-provider",
                "reverse_order": False
            },
            "token_usage": {"input_tokens": 1000000, "output_tokens": 1000000, "total_tokens": 2000000},
            "per_case_verdicts": [
                {
                    "case_id": "c1",
                    "status": "success",
                    "actual_winner": "model_a",
                    "score_a_actual": 8.0,
                    "score_b_actual": 7.0,
                    "confidence": 0.8,
                    "latency_ms": 120.0,
                    "tokens": {"input": 10000, "output": 5000}
                }
            ]
        }
    }
    
    (exp_dir / "summary.json").write_text(json.dumps(summary_data), encoding="utf-8")
    (exp_dir / "baseline.json").write_text(json.dumps(baseline_data), encoding="utf-8")
    (exp_dir / "input.json").write_text(json.dumps([{"case_id": "c1"}]), encoding="utf-8")
    
    out_dir = tmp_path / "out"
    generator = ReportGenerator(token_costs={
        "test-model": {"input_per_million": 1.5, "output_per_million": 3.0}
    })
    
    report = generator.generate_report_from_experiment(str(exp_dir), str(out_dir))
    
    # 1. Verify JSON output
    json_path = out_dir / "consolidated_report.json"
    assert json_path.exists()
    consolidated = json.loads(json_path.read_text(encoding="utf-8"))
    assert consolidated["configuration"]["judge_model"] == "test-model"
    assert consolidated["estimated_cost_usd"]["total"] == pytest.approx(4.5)
    
    # 2. Verify CSV output
    csv_path = out_dir / "per_case_verdicts.csv"
    assert csv_path.exists()
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)
        assert rows[0] == [
            "case_id", "status", "actual_winner", "score_a_actual", "score_b_actual",
            "confidence", "latency_ms", "input_tokens", "output_tokens", "estimated_cost"
        ]
        assert rows[1][0] == "c1"
        assert rows[1][9] == "$0.030000"

    # 3. Verify Markdown summary output
    md_path = out_dir / "summary_report.md"
    assert md_path.exists()
    md_content = md_path.read_text(encoding="utf-8")
    assert "test-model" in md_content
    assert "$4.500000" in md_content
