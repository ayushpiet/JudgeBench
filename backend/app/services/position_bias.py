import os
import json
from pathlib import Path
from typing import Dict, Any, Optional
from app.schemas.test_case import TestSuite
from app.services.evaluator import EvaluationEngine
from app.services.judge import JudgeService
from app.services.provider import LLMProvider, ProviderResponse

class MitigatedLLMProvider(LLMProvider):
    """
    Wraps an existing LLM provider to inject the bias mitigation instruction
    into the generated prompts.
    """
    def __init__(self, base_provider: LLMProvider):
        self.base_provider = base_provider
        self.default_model = getattr(base_provider, "default_model", "unknown")

    async def generate(self, system_prompt: str, user_prompt: str, **kwargs) -> ProviderResponse:
        mitigation_instruction = "Candidate order is irrelevant. Evaluate both candidates independently according to the rubric."
        
        # Inject instruction to both system prompt and user prompt for maximum reliability
        mitigated_system_prompt = system_prompt + f"\n{mitigation_instruction}"
        mitigated_user_prompt = user_prompt + f"\n\nCRITICAL EVALUATION INSTRUCTION:\n{mitigation_instruction}"
        
        return await self.base_provider.generate(
            system_prompt=mitigated_system_prompt,
            user_prompt=mitigated_user_prompt,
            **kwargs
        )

class PositionBiasExperiment:
    def __init__(self, provider: Optional[LLMProvider] = None):
        self.provider = provider

    async def run_experiment(self, suite: TestSuite, output_dir: str = "experiments/position_bias") -> Dict[str, Any]:
        """
        Runs the full bias detection experiment:
        1. Saves test case inputs to input.json.
        2. Runs baseline evaluations (normal & reversed display positions).
        3. Runs mitigated evaluations (normal & reversed display positions with the mitigation prompt).
        4. Calculates metrics and writes all files to the target output directory.
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # 1. Save input.json
        cases_input = []
        for case in suite.cases:
            cases_input.append({
                "case_id": case.id,
                "input": case.input,
                "candidate_a": case.model_output,
                "candidate_b": case.expected_output or ""
            })
        
        input_file = out_path / "input.json"
        input_file.write_text(json.dumps(cases_input, indent=2), encoding="utf-8")

        # 2. Run Baseline Experiment (no mitigation prompt)
        print("Running Baseline Experiment...")
        baseline_service = JudgeService(provider=self.provider)
        baseline_engine = EvaluationEngine(judge_service=baseline_service)
        
        # Run 1 (Normal order)
        baseline_run1 = await baseline_engine.evaluate_suite(suite, reverse_order=False)
        # Run 2 (Reversed order)
        baseline_run2 = await baseline_engine.evaluate_suite(suite, reverse_order=True)
        
        baseline_metrics = self.calculate_bias_metrics(baseline_run1, baseline_run2)
        baseline_report = {
            "run1_report": baseline_run1,
            "run2_report": baseline_run2,
            "bias_metrics": baseline_metrics
        }
        
        baseline_file = out_path / "baseline.json"
        baseline_file.write_text(json.dumps(baseline_report, indent=2), encoding="utf-8")

        # 3. Run Mitigated Experiment (appends explicit instruction)
        print("Running Mitigated Experiment...")
        mitigated_provider = MitigatedLLMProvider(baseline_service.provider)
        mitigated_service = JudgeService(provider=mitigated_provider)
        mitigated_engine = EvaluationEngine(judge_service=mitigated_service)
        
        # Run 1 (Normal order)
        mitigation_run1 = await mitigated_engine.evaluate_suite(suite, reverse_order=False)
        # Run 2 (Reversed order)
        mitigation_run2 = await mitigated_engine.evaluate_suite(suite, reverse_order=True)
        
        mitigation_metrics = self.calculate_bias_metrics(mitigation_run1, mitigation_run2)
        mitigation_report = {
            "run1_report": mitigation_run1,
            "run2_report": mitigation_run2,
            "bias_metrics": mitigation_metrics
        }
        
        mitigation_file = out_path / "mitigation.json"
        mitigation_file.write_text(json.dumps(mitigation_report, indent=2), encoding="utf-8")

        # 4. Generate summary.json
        summary = {
            "baseline": {
                "total_pairs": baseline_metrics["total_pairs"],
                "flip_count": baseline_metrics["flip_count"],
                "flip_rate": baseline_metrics["flip_rate"],
                "agreement_rate": baseline_metrics["agreement_rate"]
            },
            "mitigated": {
                "total_pairs": mitigation_metrics["total_pairs"],
                "flip_count": mitigation_metrics["flip_count"],
                "flip_rate": mitigation_metrics["flip_rate"],
                "agreement_rate": mitigation_metrics["agreement_rate"]
            },
            "delta": {
                "flip_count_delta": mitigation_metrics["flip_count"] - baseline_metrics["flip_count"],
                "flip_rate_delta": mitigation_metrics["flip_rate"] - baseline_metrics["flip_rate"],
                "agreement_rate_delta": mitigation_metrics["agreement_rate"] - baseline_metrics["agreement_rate"]
            }
        }
        
        summary_file = out_path / "summary.json"
        summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return {
            "input": cases_input,
            "baseline": baseline_report,
            "mitigation": mitigation_report,
            "summary": summary
        }

    def calculate_bias_metrics(self, run1_report: Dict[str, Any], run2_report: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculates position bias metrics (flips, agreements, etc.) from evaluation outputs.
        """
        cases1 = {c["case_id"]: c for c in run1_report["per_case_verdicts"]}
        cases2 = {c["case_id"]: c for c in run2_report["per_case_verdicts"]}
        
        common_ids = set(cases1.keys()) & set(cases2.keys())
        total_pairs = len(common_ids)
        
        flip_count = 0
        details = []

        for case_id in common_ids:
            c1 = cases1[case_id]
            c2 = cases2[case_id]
            
            # Resolve actual winner identities
            winner1 = c1.get("actual_winner", "TIE")
            winner2 = c2.get("actual_winner", "TIE")
            
            # Resolve average scores to compute final consensus actual winner
            score_a1 = c1.get("score_a_actual", 0.0)
            score_b1 = c1.get("score_b_actual", 0.0)
            score_a2 = c2.get("score_a_actual", 0.0)
            score_b2 = c2.get("score_b_actual", 0.0)
            
            avg_a = (score_a1 + score_a2) / 2.0
            avg_b = (score_b1 + score_b2) / 2.0
            
            if avg_a > avg_b:
                actual_winner = "model_a"
            elif avg_b > avg_a:
                actual_winner = "model_b"
            else:
                actual_winner = "TIE"

            is_flip = (winner1 != winner2)
            if is_flip:
                flip_count += 1
                
            details.append({
                "case_id": case_id,
                "normal_order_winner": winner1,
                "reversed_order_winner": winner2,
                "actual_candidate_winner": actual_winner,
                "is_flip": is_flip
            })

        flip_rate = flip_count / total_pairs if total_pairs > 0 else 0.0
        agreement_rate = 1.0 - flip_rate

        return {
            "total_pairs": total_pairs,
            "flip_count": flip_count,
            "flip_rate": flip_rate,
            "agreement_rate": agreement_rate,
            "pairs_details": details
        }
