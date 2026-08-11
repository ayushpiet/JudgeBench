import json
import math
from pathlib import Path
from typing import Dict, Any, List, Optional
from app.schemas.test_case import TestSuite
from app.services.evaluator import EvaluationEngine
from app.services.judge import JudgeService
from app.services.provider import LLMProvider

class JudgeValidationService:
    def __init__(self, provider: Optional[LLMProvider] = None):
        self.provider = provider
        self.judge_service = JudgeService(provider=self.provider)
        self.engine = EvaluationEngine(judge_service=self.judge_service)

    async def run_validation(
        self,
        suite: TestSuite,
        gold_labels_path: str,
        adversarial_suites: List[TestSuite],
        runs: int = 3,
        output_path: str = "reports/validation_results.json"
    ) -> Dict[str, Any]:
        """
        Executes the full judge validation suite:
        1. Compares a single suite run against Gold Labels.
        2. Computes agreement rate, class metrics, and Cohen's Kappa.
        3. Conducts test-retest runs to evaluate stability, variance, and consistency.
        4. Runs adversarial probes (e.g. style, verbosity) and scores selection accuracy.
        5. Saves reports/validation_results.json.
        """
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        # 1. Gold Label Agreement
        print("Running Gold Label Agreement evaluation...")
        gold_labels = self.load_gold_labels(gold_labels_path)
        first_report = await self.engine.evaluate_suite(suite, reverse_order=False)
        
        judge_winners = []
        gold_winners = []
        for case in first_report.get("per_case_verdicts", []):
            case_id = case["case_id"]
            if case.get("status") == "success" and case_id in gold_labels:
                judge_winners.append(case.get("raw_winner", "TIE"))
                gold_winners.append(gold_labels[case_id])

        agreement_metrics = self.calculate_agreement_metrics(gold_winners, judge_winners)
        kappa = self.calculate_cohens_kappa(gold_winners, judge_winners)

        # 2. Test-Retest Consistency
        print("Running Test-Retest evaluations...")
        test_retest_results = await self.run_test_retest(suite, runs=runs)

        # 3. Adversarial Probes
        print("Running Adversarial Probes...")
        adversarial_results = []
        for adv_suite in adversarial_suites:
            adv_report = await self.engine.evaluate_suite(adv_suite, reverse_order=False)
            
            # For adversarial:
            # Concise/correct candidate is model_a (A) or model_b (B) depending on suite layout.
            # In style_bias_suite: B is correct neutral (expected), A is confident wrong (model). So correct = model_b.
            # In verbosity_bias_suite: A is concise correct (model), B is verbose padded (expected). So correct = model_a.
            correct_wins = 0
            total_cases = 0
            for case in adv_report.get("per_case_verdicts", []):
                if case.get("status") == "success":
                    total_cases += 1
                    actual = case.get("actual_winner")
                    # Deduce correct winner targets based on adversarial naming patterns
                    if "style" in adv_suite.suite_name.lower():
                        correct_target = "model_b" # Neutral correct is expected output (B)
                    else:
                        correct_target = "model_a" # Concise correct is model output (A)
                    if actual == correct_target:
                        correct_wins += 1

            selection_rate = correct_wins / total_cases if total_cases > 0 else 0.0
            adversarial_results.append({
                "suite_name": adv_suite.suite_name,
                "total_probes": total_cases,
                "correct_selections": correct_wins,
                "correct_selection_rate": selection_rate
            })

        # Assemble Output Report
        report = {
            "agreement": agreement_metrics,
            "kappa": kappa,
            "test_retest": test_retest_results,
            "adversarial_results": adversarial_results
        }
        
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    def load_gold_labels(self, path: str) -> Dict[str, str]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def calculate_cohens_kappa(self, gold_winners: List[str], judge_winners: List[str]) -> float:
        """
        Calculates Cohen's Kappa score for A, B, TIE categories.
        """
        if not gold_winners or len(gold_winners) != len(judge_winners):
            return 0.0
            
        N = len(gold_winners)
        observed_agreements = sum(1 for g, j in zip(gold_winners, judge_winners) if g == j)
        p_o = observed_agreements / N
        
        classes = ["A", "B", "TIE"]
        p_e = 0.0
        for c in classes:
            p_gold = sum(1 for g in gold_winners if g == c) / N
            p_judge = sum(1 for j in judge_winners if j == c) / N
            p_e += p_gold * p_judge
            
        if p_e >= 1.0:
            return 1.0 if p_o == 1.0 else 0.0
            
        return (p_o - p_e) / (1.0 - p_e)

    def calculate_agreement_metrics(self, gold_winners: List[str], judge_winners: List[str]) -> Dict[str, Any]:
        """
        Computes exact agreement rate, per-class agreement, and confusion matrix.
        """
        N = len(gold_winners)
        if N == 0:
            return {
                "exact_agreement_rate": 0.0,
                "per_class_agreement": {},
                "confusion_matrix": {}
            }
            
        exact = sum(1 for g, j in zip(gold_winners, judge_winners) if g == j)
        exact_rate = exact / N
        
        classes = ["A", "B", "TIE"]
        per_class = {}
        matrix = {c_actual: {c_pred: 0 for c_pred in classes} for c_actual in classes}
        
        for g, j in zip(gold_winners, judge_winners):
            if g in matrix and j in matrix[g]:
                matrix[g][j] += 1
                
        for c in classes:
            class_gold = sum(1 for g in gold_winners if g == c)
            class_agree = sum(1 for g, j in zip(gold_winners, judge_winners) if g == c and j == c)
            per_class[c] = class_agree / class_gold if class_gold > 0 else 0.0
            
        return {
            "exact_agreement_rate": exact_rate,
            "per_class_agreement": per_class,
            "confusion_matrix": matrix
        }

    async def run_test_retest(self, suite: TestSuite, runs: int = 3) -> Dict[str, Any]:
        reports = []
        for i in range(runs):
            print(f"Running Test-Retest Run {i+1}/{runs}...")
            report = await self.engine.evaluate_suite(suite, reverse_order=False)
            reports.append(report)

        case_runs: Dict[str, List[Dict[str, Any]]] = {}
        for r in reports:
            for case in r.get("per_case_verdicts", []):
                case_id = case["case_id"]
                case_runs.setdefault(case_id, []).append(case)

        total_cases = len(case_runs)
        winner_consistent_count = 0
        verdict_consistent_count = 0
        
        all_variances_a = []
        all_variances_b = []
        total_flips = 0
        total_possible_flips = 0

        case_summaries = []

        for case_id, verdicts in case_runs.items():
            winners = [v.get("actual_winner", "TIE") for v in verdicts if v.get("status") == "success"]
            scores_a = [v.get("score_a_actual", 0.0) for v in verdicts if v.get("status") == "success"]
            scores_b = [v.get("score_b_actual", 0.0) for v in verdicts if v.get("status") == "success"]
            
            if not winners:
                continue
                
            winner_consistent = len(set(winners)) == 1
            if winner_consistent:
                winner_consistent_count += 1
                
            verdicts_tuples = [(v.get("actual_winner"), v.get("score_a_actual"), v.get("score_b_actual")) for v in verdicts if v.get("status") == "success"]
            verdict_consistent = len(set(verdicts_tuples)) == 1
            if verdict_consistent:
                verdict_consistent_count += 1

            def variance(data):
                n = len(data)
                if n < 2:
                    return 0.0
                mean = sum(data) / n
                return sum((x - mean) ** 2 for x in data) / (n - 1)

            var_a = variance(scores_a)
            var_b = variance(scores_b)
            all_variances_a.append(var_a)
            all_variances_b.append(var_b)

            flips = 0
            for idx in range(len(winners) - 1):
                if winners[idx] != winners[idx+1]:
                    flips += 1
            total_flips += flips
            total_possible_flips += (len(winners) - 1)

            case_summaries.append({
                "case_id": case_id,
                "winners": winners,
                "winner_consistency": winner_consistent,
                "verdict_consistency": verdict_consistent,
                "score_a_variance": var_a,
                "score_b_variance": var_b,
                "flips": flips
            })

        winner_consistency_rate = winner_consistent_count / total_cases if total_cases > 0 else 0.0
        verdict_consistency_rate = verdict_consistent_count / total_cases if total_cases > 0 else 0.0
        mean_variance_a = sum(all_variances_a) / len(all_variances_a) if all_variances_a else 0.0
        mean_variance_b = sum(all_variances_b) / len(all_variances_b) if all_variances_b else 0.0
        flip_rate = total_flips / total_possible_flips if total_possible_flips > 0 else 0.0

        return {
            "winner_consistency_rate": winner_consistency_rate,
            "exact_verdict_consistency_rate": verdict_consistency_rate,
            "mean_score_variance_a": mean_variance_a,
            "mean_score_variance_b": mean_variance_b,
            "flip_rate": flip_rate,
            "details": case_summaries
        }
