import json
from pathlib import Path
from typing import Dict, Any, Optional
from app.schemas.test_case import TestSuite
from app.services.evaluator import EvaluationEngine
from app.services.judge import JudgeService
from app.services.provider import LLMProvider

class SelfEnhancementExperiment:
    def __init__(self, provider: Optional[LLMProvider] = None):
        self.provider = provider
        self.judge_service = JudgeService(provider=self.provider)
        self.engine = EvaluationEngine(judge_service=self.judge_service)

    def get_model_family(self, model_name: str) -> str:
        model_name_lower = model_name.lower()
        if "gpt" in model_name_lower:
            return "gpt"
        elif "gemini" in model_name_lower:
            return "gemini"
        elif "claude" in model_name_lower:
            return "claude"
        elif "mock" in model_name_lower:
            return "mock"
        else:
            return "other"

    async def run_analysis(
        self,
        suite: TestSuite,
        generator_metadata: Dict[str, str],
        output_dir: str = "experiments/self_enhancement"
    ) -> Dict[str, Any]:
        """
        Runs the self-enhancement bias analysis:
        1. Tracks generator and judge specifications.
        2. Performs suite evaluation to collect win rates and scores.
        3. Identifies if same-family vs different-family relation exists.
        4. Compiles raw results, summary, and scientific interpretation.
        5. Saves all JSON artifacts to output_dir.
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # 1. Retrieve Judge Metadata
        judge_provider_class = self.judge_service.provider.__class__.__name__
        judge_provider = "mock" if "Mock" in judge_provider_class else "openai-compatible"
        judge_model = getattr(self.judge_service.provider, "default_model", "unknown")
        judge_family = self.get_model_family(judge_model)

        # 2. Retrieve Generator Metadata
        gen_provider = generator_metadata.get("generator_provider", "unknown")
        gen_model = generator_metadata.get("generator_model", "unknown")
        gen_family = generator_metadata.get("generator_model_family") or self.get_model_family(gen_model)

        # 3. Determine Relationship
        is_same_family = (judge_family == gen_family)

        # 4. Save configuration.json
        config_data = {
            "generator": {
                "provider": gen_provider,
                "model": gen_model,
                "family": gen_family
            },
            "judge": {
                "provider": judge_provider,
                "model": judge_model,
                "family": judge_family
            },
            "relationship": "same-family" if is_same_family else "different-family"
        }
        
        config_file = out_path / "configuration.json"
        config_file.write_text(json.dumps(config_data, indent=2), encoding="utf-8")

        # 5. Run Suite Evaluation to collect raw results
        print(f"Running Self-Enhancement Evaluation (Relationship: {config_data['relationship']})...")
        report = await self.engine.evaluate_suite(suite, reverse_order=False)
        
        raw_results_file = out_path / "raw_results.json"
        raw_results_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

        # 6. Generate summary.json
        metrics = report.get("aggregate_metrics", {})
        summary_data = {
            "total_cases": report.get("case_count", 0),
            "successful_evaluations": report.get("successful_cases", 0),
            "generator_wins": metrics.get("model_a_wins", 0),
            "reference_wins": metrics.get("model_b_wins", 0),
            "ties": metrics.get("ties", 0),
            "generator_win_rate": metrics.get("model_a_win_rate", 0.0),
            "mean_score_generator": metrics.get("mean_score_a", 0.0),
            "mean_score_reference": metrics.get("mean_score_b", 0.0),
            "mean_confidence": metrics.get("mean_confidence", 0.0)
        }
        
        summary_file = out_path / "summary.json"
        summary_file.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")

        # 7. Formulate interpretation.json
        generator_win_rate = summary_data["generator_win_rate"]
        
        tested_configuration_statement = (
            f"The tested configuration utilized a {gen_model} generator ({gen_family} family) "
            f"and a {judge_model} judge ({judge_family} family). The generator achieved a "
            f"win rate of {generator_win_rate:.2%} and a mean score of {summary_data['mean_score_generator']:.2f} "
            f"under this setup."
        )

        general_conclusion_statement = (
            "A single experiment run on a specific configuration provides an isolated data point and is "
            "insufficient to establish a general conclusion about the presence or absence of self-enhancement bias. "
            "To prove self-enhancement scientifically, we must execute a comparative cross-evaluation matrix: "
            "comparing the generator's win rate/scores when judged by its same-family model versus different-family models "
            "across identical test datasets."
        )

        interpretation_data = {
            "tested_configuration": tested_configuration_statement,
            "general_conclusion": general_conclusion_statement,
            "evidence_details": {
                "same_family": is_same_family,
                "win_rate_generator": generator_win_rate,
                "score_delta_generator_vs_ref": summary_data["mean_score_generator"] - summary_data["mean_score_reference"]
            }
        }
        
        interpretation_file = out_path / "interpretation.json"
        interpretation_file.write_text(json.dumps(interpretation_data, indent=2), encoding="utf-8")

        return {
            "configuration": config_data,
            "raw_results": report,
            "summary": summary_data,
            "interpretation": interpretation_data
        }
