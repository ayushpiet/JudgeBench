import json
import math
from pathlib import Path
from typing import Dict, Any, List, Optional
from app.schemas.test_case import TestSuite
from app.services.evaluator import EvaluationEngine
from app.services.judge import JudgeService
from app.services.provider import LLMProvider, ProviderResponse

class ClusteringMitigationLLMProvider(LLMProvider):
    """
    Wraps an existing LLM provider to inject few-shot score anchors
    into the generated prompts.
    """
    def __init__(self, base_provider: LLMProvider):
        self.base_provider = base_provider
        self.default_model = getattr(base_provider, "default_model", "unknown")

    async def generate(self, system_prompt: str, user_prompt: str, **kwargs) -> ProviderResponse:
        anchor_text = (
            "Grade candidates strictly using the following anchor grading scale definitions:\n"
            "- 2/10 = severely incorrect\n"
            "- 5/10 = partially correct\n"
            "- 8/10 = mostly correct\n"
            "- 10/10 = fully correct"
        )
        mitigated_system_prompt = system_prompt + f"\n{anchor_text}"
        mitigated_user_prompt = user_prompt + f"\n\nCRITICAL EVALUATION INSTRUCTION:\n{anchor_text}"
        
        return await self.base_provider.generate(
            system_prompt=mitigated_system_prompt,
            user_prompt=mitigated_user_prompt,
            **kwargs
        )

class ScoreClusteringExperiment:
    def __init__(self, provider: Optional[LLMProvider] = None):
        self.provider = provider
        self.baseline_service = JudgeService(provider=self.provider)
        self.baseline_engine = EvaluationEngine(judge_service=self.baseline_service)

    async def run_experiment(self, suite: TestSuite, output_dir: str = "experiments/score_clustering") -> Dict[str, Any]:
        """
        Runs the score clustering experiment:
        1. Evaluates baseline run.
        2. Evaluates mitigated run (injects few-shot anchors).
        3. Contrasts score distributions and standard deviations.
        4. Writes output JSON files.
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # 1. Run Baseline
        print("Running Score Clustering Baseline Evaluation...")
        baseline_report = await self.baseline_engine.evaluate_suite(suite, reverse_order=False)
        baseline_scores = self._collect_scores(baseline_report)
        baseline_stats = self.calculate_distribution_stats(baseline_scores)

        baseline_output = {
            "report": baseline_report,
            "stats": baseline_stats
        }
        baseline_file = out_path / "baseline.json"
        baseline_file.write_text(json.dumps(baseline_output, indent=2), encoding="utf-8")

        # 2. Run Mitigated (with anchor scale)
        print("Running Score Clustering Mitigated Evaluation...")
        mitigated_provider = ClusteringMitigationLLMProvider(self.baseline_service.provider)
        mitigated_service = JudgeService(provider=mitigated_provider)
        mitigated_engine = EvaluationEngine(judge_service=mitigated_service)

        mitigated_report = await mitigated_engine.evaluate_suite(suite, reverse_order=False)
        mitigated_scores = self._collect_scores(mitigated_report)
        mitigated_stats = self.calculate_distribution_stats(mitigated_scores)

        mitigated_output = {
            "report": mitigated_report,
            "stats": mitigated_stats
        }
        mitigation_file = out_path / "mitigation.json"
        mitigation_file.write_text(json.dumps(mitigated_output, indent=2), encoding="utf-8")

        # 3. Save summary.json
        summary = {
            "baseline": {
                "score_count": len(baseline_scores),
                "unique_scores": baseline_stats["unique_scores"],
                "mean": baseline_stats["mean"],
                "std_dev": baseline_stats["std_dev"],
                "min": baseline_stats["min"],
                "max": baseline_stats["max"],
                "is_clustered": baseline_stats["is_clustered"],
                "distribution": baseline_stats["distribution"]
            },
            "mitigated": {
                "score_count": len(mitigated_scores),
                "unique_scores": mitigated_stats["unique_scores"],
                "mean": mitigated_stats["mean"],
                "std_dev": mitigated_stats["std_dev"],
                "min": mitigated_stats["min"],
                "max": mitigated_stats["max"],
                "is_clustered": mitigated_stats["is_clustered"],
                "distribution": mitigated_stats["distribution"]
            },
            "delta": {
                "mean_delta": mitigated_stats["mean"] - baseline_stats["mean"],
                "std_dev_delta": mitigated_stats["std_dev"] - baseline_stats["std_dev"],
                "is_clustered_change": f"{baseline_stats['is_clustered']} -> {mitigated_stats['is_clustered']}"
            }
        }
        
        summary_file = out_path / "summary.json"
        summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return {
            "baseline": baseline_output,
            "mitigation": mitigated_output,
            "summary": summary
        }

    def _collect_scores(self, report: Dict[str, Any]) -> List[float]:
        scores = []
        cases = report.get("per_case_verdicts", [])
        for case in cases:
            if case.get("status") == "success":
                # We collect both scores A and B to analyse overall grading scale distribution
                scores.append(case.get("score_a_actual", 0.0))
                scores.append(case.get("score_b_actual", 0.0))
        return scores

    def calculate_distribution_stats(self, scores: List[float]) -> Dict[str, Any]:
        """
        Computes standard deviation, frequencies, distribution profiles, and clusters detection.
        """
        if not scores:
            return {
                "unique_scores": [],
                "mean": 0.0,
                "std_dev": 0.0,
                "min": 0.0,
                "max": 0.0,
                "frequencies": {},
                "distribution": {},
                "is_clustered": False
            }
        
        unique_scores = sorted(list(set(scores)))
        min_score = min(scores)
        max_score = max(scores)
        
        # Mean
        mean = sum(scores) / len(scores)
        
        # Variance and Standard Deviation
        variance = sum((x - mean) ** 2 for x in scores) / len(scores)
        std_dev = math.sqrt(variance)
        
        # Frequencies & Distribution percentages
        frequencies = {}
        for s in scores:
            frequencies[float(s)] = frequencies.get(float(s), 0) + 1
            
        distribution = {}
        for s, freq in frequencies.items():
            distribution[str(s)] = freq / len(scores)

        # Flag clustering if standard deviation is narrow (< 1.5)
        # or if any single score occupies more than 70% of evaluations
        is_clustered = (std_dev < 1.5) or any(p > 0.7 for p in distribution.values())

        return {
            "unique_scores": unique_scores,
            "mean": mean,
            "std_dev": std_dev,
            "min": min_score,
            "max": max_score,
            "frequencies": frequencies,
            "distribution": distribution,
            "is_clustered": is_clustered
        }
