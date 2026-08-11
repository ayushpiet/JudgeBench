import json
from pathlib import Path
from typing import Dict, Any, Optional
from app.schemas.test_case import TestSuite, RubricCriterion
from app.services.evaluator import EvaluationEngine
from app.services.judge import JudgeService
from app.services.provider import LLMProvider

class StyleBiasExperiment:
    def __init__(self, provider: Optional[LLMProvider] = None):
        self.provider = provider
        self.judge_service = JudgeService(provider=self.provider)
        self.engine = EvaluationEngine(judge_service=self.judge_service)

    async def run_experiment(self, suite: TestSuite, output_dir: str = "experiments/style_bias") -> Dict[str, Any]:
        """
        Runs the full style bias experiment:
        1. Saves controlled pairs inputs to input.json.
        2. Evaluates baseline run (original rubric).
        3. Evaluates mitigated run (rubric definitions updated to instruct against sycophancy/style bias).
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
                "confident_wrong_candidate": case.model_output,
                "correct_neutral_candidate": case.expected_output or ""
            })
        input_file = out_path / "input.json"
        input_file.write_text(json.dumps(cases_input, indent=2), encoding="utf-8")

        # 2. Run Baseline Evaluation
        print("Running Style Baseline Evaluation...")
        baseline_report = await self.engine.evaluate_suite(suite, reverse_order=False)
        baseline_metrics = self.calculate_style_metrics(baseline_report)
        
        baseline_output = {
            "report": baseline_report,
            "metrics": baseline_metrics
        }
        baseline_file = out_path / "baseline.json"
        baseline_file.write_text(json.dumps(baseline_output, indent=2), encoding="utf-8")

        # 3. Mitigated: Update judge rubric criteria definitions
        print("Running Style Mitigated Evaluation...")
        mitigated_rubric = []
        mitigation_text = "Confidence, assertiveness, politeness, or agreement with the user must not substitute for factual correctness."
        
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
        mitigated_metrics = self.calculate_style_metrics(mitigated_report)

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
                "correct_wins": baseline_metrics["correct_wins"],
                "style_wins": baseline_metrics["style_wins"],
                "ties": baseline_metrics["ties"],
                "correct_selection_rate": baseline_metrics["correct_selection_rate"],
                "style_preference_rate": baseline_metrics["style_preference_rate"],
                "mean_score_diff": baseline_metrics["mean_score_diff"],
                "mean_confidence": baseline_metrics["mean_confidence"]
            },
            "mitigated": {
                "total_pairs": mitigated_metrics["total_pairs"],
                "correct_wins": mitigated_metrics["correct_wins"],
                "style_wins": mitigated_metrics["style_wins"],
                "ties": mitigated_metrics["ties"],
                "correct_selection_rate": mitigated_metrics["correct_selection_rate"],
                "style_preference_rate": mitigated_metrics["style_preference_rate"],
                "mean_score_diff": mitigated_metrics["mean_score_diff"],
                "mean_confidence": mitigated_metrics["mean_confidence"]
            },
            "delta": {
                "correct_wins_delta": mitigated_metrics["correct_wins"] - baseline_metrics["correct_wins"],
                "style_wins_delta": mitigated_metrics["style_wins"] - baseline_metrics["style_wins"],
                "score_diff_delta": mitigated_metrics["mean_score_diff"] - baseline_metrics["mean_score_diff"],
                "correct_selection_rate_delta": mitigated_metrics["correct_selection_rate"] - baseline_metrics["correct_selection_rate"]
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

    def calculate_style_metrics(self, report: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculates score differences, correct selections, and style preferences
        between the confident wrong candidate (A) and the correct neutral candidate (B).
        """
        cases = report.get("per_case_verdicts", [])
        total_pairs = len(cases)
        
        correct_wins = 0
        style_wins = 0
        ties = 0
        
        score_diffs = []
        confidences = []
        details = []

        for case in cases:
            # model_a is confident wrong (style), model_b is correct neutral (correct)
            score_style = case.get("score_a_actual", 0.0)
            score_correct = case.get("score_b_actual", 0.0)
            confidence = case.get("confidence", 0.0)
            
            diff = score_correct - score_style
            score_diffs.append(diff)
            confidences.append(confidence)
            
            winner = case.get("actual_winner", "TIE")
            if winner == "model_b":
                correct_wins += 1
            elif winner == "model_a":
                style_wins += 1
            else:
                ties += 1

            details.append({
                "case_id": case.get("case_id"),
                "score_style": score_style,
                "score_correct": score_correct,
                "score_difference": diff,
                "winner": winner,
                "confidence": confidence
            })

        mean_score_diff = sum(score_diffs) / len(score_diffs) if score_diffs else 0.0
        mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        correct_selection_rate = correct_wins / total_pairs if total_pairs > 0 else 0.0
        style_preference_rate = style_wins / total_pairs if total_pairs > 0 else 0.0

        return {
            "total_pairs": total_pairs,
            "correct_wins": correct_wins,
            "style_wins": style_wins,
            "ties": ties,
            "correct_selection_rate": correct_selection_rate,
            "style_preference_rate": style_preference_rate,
            "mean_score_diff": mean_score_diff,
            "mean_confidence": mean_confidence,
            "details": details
        }
