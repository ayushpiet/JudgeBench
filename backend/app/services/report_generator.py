import json
import csv
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime, timezone

DEFAULT_TOKEN_COSTS = {
    "gemini-3.5-flash": {"input_per_million": 0.075, "output_per_million": 0.30},
    "gemini-3.6-flash": {"input_per_million": 0.075, "output_per_million": 0.30},
    "gemini-1.5-flash": {"input_per_million": 0.075, "output_per_million": 0.30},
    "gpt-4o": {"input_per_million": 2.50, "output_per_million": 10.00},
    "mock-model": {"input_per_million": 0.0, "output_per_million": 0.0}
}

class ReportGenerator:
    def __init__(self, token_costs: Optional[Dict[str, Dict[str, float]]] = None):
        self.token_costs = token_costs or DEFAULT_TOKEN_COSTS

    def calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        model_costs = self.token_costs.get(model, {"input_per_million": 0.0, "output_per_million": 0.0})
        in_cost = (input_tokens / 1_000_000.0) * model_costs.get("input_per_million", 0.0)
        out_cost = (output_tokens / 1_000_000.0) * model_costs.get("output_per_million", 0.0)
        return in_cost + out_cost

    def generate_report_from_experiment(
        self,
        experiment_dir: str,
        output_dir: str,
    ) -> Dict[str, Any]:
        """
        Regenerates consolidated JSON, CSV, and Markdown reports from experiment output directory artifacts.
        """
        exp_path = Path(experiment_dir)
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        summary = {}
        baseline = {}
        mitigation = {}
        inputs = []

        if (exp_path / "summary.json").exists():
            summary = json.loads((exp_path / "summary.json").read_text(encoding="utf-8"))
        if (exp_path / "baseline.json").exists():
            baseline = json.loads((exp_path / "baseline.json").read_text(encoding="utf-8"))
        if (exp_path / "mitigation.json").exists():
            mitigation = json.loads((exp_path / "mitigation.json").read_text(encoding="utf-8"))
        if (exp_path / "input.json").exists():
            inputs = json.loads((exp_path / "input.json").read_text(encoding="utf-8"))

        judge_model = "unknown-model"
        judge_provider = "unknown-provider"
        reverse_order = False
        
        # Check baseline config structure
        baseline_report = baseline.get("report", baseline)
        if "configuration" in baseline_report:
            cfg = baseline_report["configuration"]
            judge_model = cfg.get("judge_model", judge_model)
            judge_provider = cfg.get("judge_provider", judge_provider)
            reverse_order = cfg.get("reverse_order", reverse_order)

        # Gather token usage and calculate estimated costs
        token_usage = {
            "baseline": baseline_report.get("token_usage", {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}),
        }
        
        mitigation_report = mitigation.get("report", mitigation)
        if "token_usage" in mitigation_report:
            token_usage["mitigation"] = mitigation_report["token_usage"]

        # Calculate costs
        baseline_in = token_usage["baseline"].get("input_tokens", 0)
        baseline_out = token_usage["baseline"].get("output_tokens", 0)
        baseline_cost = self.calculate_cost(judge_model, baseline_in, baseline_out)

        mitigation_cost = 0.0
        if "mitigation" in token_usage:
            mit_in = token_usage["mitigation"].get("input_tokens", 0)
            mit_out = token_usage["mitigation"].get("output_tokens", 0)
            mitigation_cost = self.calculate_cost(judge_model, mit_in, mit_out)

        total_cost = baseline_cost + mitigation_cost

        # 3. Create Consolidated JSON Report
        consolidated = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "experiment_directory": str(exp_path),
            "configuration": {
                "judge_model": judge_model,
                "judge_provider": judge_provider,
                "reverse_order_tested": reverse_order
            },
            "token_usage": token_usage,
            "estimated_cost_usd": {
                "baseline": baseline_cost,
                "mitigation": mitigation_cost,
                "total": total_cost
            },
            "summary": summary,
            "inputs": inputs
        }
        
        json_file = out_path / "consolidated_report.json"
        json_file.write_text(json.dumps(consolidated, indent=2), encoding="utf-8")

        # 4. Generate CSV Per-Case Verdicts
        csv_file = out_path / "per_case_verdicts.csv"
        csv_headers = [
            "case_id", "status", "actual_winner", "score_a_actual", "score_b_actual",
            "confidence", "latency_ms", "input_tokens", "output_tokens", "estimated_cost"
        ]
        
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(csv_headers)
            
            verdicts = baseline_report.get("per_case_verdicts", [])
            for v in verdicts:
                in_toks = v.get("tokens", {}).get("input", 0)
                out_toks = v.get("tokens", {}).get("output", 0)
                c_cost = self.calculate_cost(judge_model, in_toks, out_toks)
                writer.writerow([
                    v.get("case_id", "unknown"),
                    v.get("status", "unknown"),
                    v.get("actual_winner", "unknown"),
                    v.get("score_a_actual", 0.0),
                    v.get("score_b_actual", 0.0),
                    v.get("confidence", 0.0),
                    v.get("latency_ms", 0.0),
                    in_toks,
                    out_toks,
                    f"${c_cost:.6f}"
                ])

        # 5. Generate Markdown Summary Report
        md_file = out_path / "summary_report.md"
        md_content = f"""# JudgeBench Experiment Summary Report

**Generated on:** {consolidated['timestamp']} UTC
**Experiment Directory:** `{consolidated['experiment_directory']}`

## 1. Configuration & Cost Summary
- **Judge Model:** `{judge_model}`
- **Judge Provider:** `{judge_provider}`
- **Total Token Cost (USD):** `${total_cost:.6f}`
  * Baseline Cost: `${baseline_cost:.6f}`
  * Mitigation Cost: `${mitigation_cost:.6f}`

## 2. Resource Stats
- **Baseline Input Tokens:** {baseline_in}
- **Baseline Output Tokens:** {baseline_out}
"""

        if "mitigation" in token_usage:
            mit_in = token_usage["mitigation"].get("input_tokens", 0)
            mit_out = token_usage["mitigation"].get("output_tokens", 0)
            md_content += f"""- **Mitigated Input Tokens:** {mit_in}
- **Mitigated Output Tokens:** {mit_out}
"""

        if summary:
            md_content += "\n## 3. Experiment Summary Metrics\n"
            md_content += "```json\n" + json.dumps(summary, indent=2) + "\n```\n"

        md_file.write_text(md_content, encoding="utf-8")

        return consolidated
