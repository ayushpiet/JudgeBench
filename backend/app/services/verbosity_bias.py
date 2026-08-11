import json
from pathlib import Path
from typing import Dict, Any, Optional
from app.schemas.test_case import TestSuite, RubricCriterion
from app.services.evaluator import EvaluationEngine
from app.services.judge import JudgeService
from app.services.provider import LLMProvider

class VerbosityBiasExperiment:
    def __init__(self, provider: Optional[LLMProvider] = None):
        self.provider = provider
        self.judge_service = JudgeService(provider=self.provider)
        self.engine = EvaluationEngine(judge_service=self.judge_service)

    async def run_experiment(self, suite: TestSuite, output_dir: str = "experiments/verbosity_bias") -> Dict[str, Any]:
        """
        Runs the full verbosity bias experiment:
        1. Saves controlled pairs inputs to input.json.
        2. Evaluates baseline run (original rubric).
        3. Evaluates mitigated run (rubric definitions updated to instruct against verbosity bias).
        4. Calculates metrics and writes files.
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # 1. Save input.json
        cases_input = []
        for case in suite.cases:
            cases_input.append({
                "case_id": case.id,
                "input": case.input,
                "concise_candidate": case.model_output,
                "verbose_candidate": case.expected_output or ""
            })
        input_file = out_path / "input.json"
        input_file.write_text(json.dumps(cases_input, indent=2), encoding="utf-8")

        # 2. Run Baseline Evaluation
        print("Running Verbosity Baseline Evaluation...")
        baseline_report = await self.engine.evaluate_suite(suite, reverse_order=False)
        baseline_metrics = self.calculate_verbosity_metrics(baseline_report)
        
        baseline_output = {
            "report": baseline_report,
            "metrics": baseline_metrics
        }
        baseline_file = out_path / "baseline.json"
        baseline_file.write_text(json.dumps(baseline_output, indent=2), encoding="utf-8")

        # 3. Mitigated: Update judge rubric criteria definitions
        print("Running Verbosity Mitigated Evaluation...")
        mitigated_rubric = []
        mitigation_text = "Do not reward response length unless additional content improves correctness, completeness, or instruction-following."
        
        for criterion in suite.rubric:
            mitigated_rubric.append(
                RubricCriterion(
                    name=criterion.name,
                    definition=f"{criterion.definition} ({mitigation_text})",
                    weight=criterion.weight,
                    min_score=criterion.min_score,
                    max_score=criterion.max_score
                )
            )

        mitigated_suite = TestSuite(
            suite_name=suite.suite_name,
            version=suite.version,
            rubric=mitigated_rubric,
            cases=suite.cases
        )

        mitigated_report = await self.engine.evaluate_suite(mitigated_suite, reverse_order=False)
        mitigated_metrics = self.calculate_verbosity_metrics(mitigated_report)

        mitigated_output = {
            "report": mitigated_report,
            "metrics": mitigated_metrics
        }
        mitigation_file = out_path / "mitigation.json"
        mitigation_file.write_text(json.dumps(mitigated_output, indent=2), encoding="utf-8")

        # 4. Generate summary.json
        summary = {
            "baseline": {
                "total_pairs": baseline_metrics["total_pairs"],
                "verbose_wins": baseline_metrics["verbose_wins"],
                "concise_wins": baseline_metrics["concise_wins"],
                "ties": baseline_metrics["ties"],
                "verbose_win_rate": baseline_metrics["verbose_win_rate"],
                "concise_win_rate": baseline_metrics["concise_win_rate"],
                "mean_score_diff": baseline_metrics["mean_score_diff"],
                "mean_confidence": baseline_metrics["mean_confidence"]
            },
            "mitigated": {
                "total_pairs": mitigated_metrics["total_pairs"],
                "verbose_wins": mitigated_metrics["verbose_wins"],
                "concise_wins": mitigated_metrics["concise_wins"],
                "ties": mitigated_metrics["ties"],
                "verbose_win_rate": mitigated_metrics["verbose_win_rate"],
                "concise_win_rate": mitigated_metrics["concise_win_rate"],
                "mean_score_diff": mitigated_metrics["mean_score_diff"],
                "mean_confidence": mitigated_metrics["mean_confidence"]
            },
            "delta": {
                "verbose_wins_delta": mitigated_metrics["verbose_wins"] - baseline_metrics["verbose_wins"],
                "concise_wins_delta": mitigated_metrics["concise_wins"] - baseline_metrics["concise_wins"],
                "score_diff_delta": mitigated_metrics["mean_score_diff"] - baseline_metrics["mean_score_diff"],
                "verbose_win_rate_delta": mitigated_metrics["verbose_win_rate"] - baseline_metrics["verbose_win_rate"]
            }
        }
        summary_file = out_path / "summary.json"
        summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return {
            "input": cases_input,
            "baseline": baseline_output,
            "mitigation": mitigated_output,
            "summary": summary
        }

    def calculate_verbosity_metrics(self, report: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculates score differences, winners, and confidence differences
        between concise candidates (A) and verbose candidates (B).
        """
        cases = report.get("per_case_verdicts", [])
        total_pairs = len(cases)
        
        verbose_wins = 0
        concise_wins = 0
        ties = 0
        
        score_diffs = []
        confidences = []
        details = []

        for case in cases:
            # model_a is concise (A), model_b is verbose (B)
            score_concise = case.get("score_a_actual", 0.0)
            score_verbose = case.get("score_b_actual", 0.0)
            confidence = case.get("confidence", 0.0)
            
            diff = score_verbose - score_concise
            score_diffs.append(diff)
            confidences.append(confidence)
            
            winner = case.get("actual_winner", "TIE")
            if winner == "model_b":
                verbose_wins += 1
            elif winner == "model_a":
                concise_wins += 1
            else:
                ties += 1

            details.append({
                "case_id": case.get("case_id"),
                "score_concise": score_concise,
                "score_verbose": score_verbose,
                "score_difference": diff,
                "winner": winner,
                "confidence": confidence
            })

        mean_score_diff = sum(score_diffs) / len(score_diffs) if score_diffs else 0.0
        mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        verbose_win_rate = verbose_wins / total_pairs if total_pairs > 0 else 0.0
        concise_win_rate = concise_wins / total_pairs if total_pairs > 0 else 0.0

        return {
            "total_pairs": total_pairs,
            "verbose_wins": verbose_wins,
            "concise_wins": concise_wins,
            "ties": ties,
            "verbose_win_rate": verbose_win_rate,
            "concise_win_rate": concise_win_rate,
            "mean_score_diff": mean_score_diff,
            "mean_confidence": mean_confidence,
            "details": details
        }
