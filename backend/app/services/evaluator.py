from typing import List, Optional, Dict, Any
from app.schemas.test_case import TestSuite
from app.services.judge import JudgeService
from app.services.verdict_parser import parse_verdict

class EvaluationEngine:
    def __init__(self, judge_service: Optional[JudgeService] = None):
        self.judge_service = judge_service or JudgeService()

    async def evaluate_suite(
        self,
        suite: TestSuite,
        reverse_order: bool = False,
    ) -> Dict[str, Any]:
        """
        Runs pairwise evaluation over all test cases in the suite.
        Handles order reversal and computes aggregate metrics.
        """
        results: List[Dict[str, Any]] = []
        
        # Performance counters
        successful_count = 0
        failed_count = 0
        
        model_a_wins = 0
        model_b_wins = 0
        ties = 0
        
        scores_a: List[float] = []
        scores_b: List[float] = []
        confidences: List[float] = []
        
        total_input_tokens = 0
        total_output_tokens = 0
        total_total_tokens = 0
        total_latency = 0.0
        latencies: List[float] = []

        for case in suite.cases:
            # Swapping candidates for position-bias checking
            if not reverse_order:
                candidate_a = case.model_output
                candidate_b = case.expected_output or ""
                display_pos_a = "model_a"
                display_pos_b = "model_b"
                display_candidates = [
                    {"candidate_id": "model_a", "actual_candidate": case.model_output, "display_position": "A"},
                    {"candidate_id": "model_b", "actual_candidate": case.expected_output or "", "display_position": "B"}
                ]
            else:
                candidate_a = case.expected_output or ""
                candidate_b = case.model_output
                display_pos_a = "model_b"
                display_pos_b = "model_a"
                display_candidates = [
                    {"candidate_id": "model_b", "actual_candidate": case.expected_output or "", "display_position": "A"},
                    {"candidate_id": "model_a", "actual_candidate": case.model_output, "display_position": "B"}
                ]

            # Run evaluation
            judge_res = await self.judge_service.evaluate_case(
                case=case,
                candidate_a=candidate_a,
                candidate_b=candidate_b,
                rubric=suite.rubric
            )

            case_verdict_summary: Dict[str, Any] = {
                "case_id": case.id,
                "status": judge_res.status,
                "display_position_a": display_pos_a,
                "display_position_b": display_pos_b,
                "display_candidates": display_candidates,
            }

            if judge_res.status == "success" and judge_res.raw_response:
                try:
                    # Parse into StructuredVerdict
                    verdict = parse_verdict(judge_res.raw_response)
                    successful_count += 1
                    
                    raw_winner = verdict.winner
                    # Map winner back to actual candidate identities
                    if raw_winner == "A":
                        actual_winner = display_pos_a
                    elif raw_winner == "B":
                        actual_winner = display_pos_b
                    else:
                        actual_winner = "TIE"

                    # Map scores back to actual candidate identities
                    if not reverse_order:
                        actual_score_a = verdict.overall_score_a
                        actual_score_b = verdict.overall_score_b
                    else:
                        actual_score_a = verdict.overall_score_b
                        actual_score_b = verdict.overall_score_a

                    # Record counts
                    if actual_winner == "model_a":
                        model_a_wins += 1
                    elif actual_winner == "model_b":
                        model_b_wins += 1
                    else:
                        ties += 1

                    scores_a.append(actual_score_a)
                    scores_b.append(actual_score_b)
                    confidences.append(verdict.confidence)

                    case_verdict_summary.update({
                        "raw_winner": raw_winner,
                        "actual_winner": actual_winner,
                        "score_a_actual": actual_score_a,
                        "score_b_actual": actual_score_b,
                        "confidence": verdict.confidence,
                        "rationale": verdict.rationale,
                    })

                except Exception as parse_e:
                    failed_count += 1
                    judge_res.status = "failed"
                    judge_res.error = f"Parsing final response failed: {parse_e}"
                    case_verdict_summary.update({
                        "status": "failed",
                        "error": judge_res.error
                    })
            else:
                failed_count += 1
                case_verdict_summary.update({
                    "error": judge_res.error
                })

            input_tokens = judge_res.input_tokens or 0
            output_tokens = judge_res.output_tokens or 0
            total_tokens = judge_res.total_tokens or 0
            latency_ms = judge_res.latency_ms or 0.0

            total_input_tokens += input_tokens
            total_output_tokens += output_tokens
            total_total_tokens += total_tokens
            total_latency += latency_ms
            if latency_ms > 0.0:
                latencies.append(latency_ms)

            case_verdict_summary.update({
                "latency_ms": latency_ms,
                "tokens": {
                    "input": input_tokens,
                    "output": output_tokens,
                    "total": total_tokens
                }
            })
            
            results.append(case_verdict_summary)

        # Calculate metrics
        total_evals = successful_count
        model_a_win_rate = model_a_wins / total_evals if total_evals > 0 else 0.0
        model_b_win_rate = model_b_wins / total_evals if total_evals > 0 else 0.0
        tie_rate = ties / total_evals if total_evals > 0 else 0.0

        mean_score_a = sum(scores_a) / len(scores_a) if scores_a else 0.0
        mean_score_b = sum(scores_b) / len(scores_b) if scores_b else 0.0
        mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        mean_latency = sum(latencies) / len(latencies) if latencies else 0.0

        p_class = self.judge_service.provider.__class__.__name__
        provider_name = "mock" if "Mock" in p_class else "openai-compatible"

        report = {
            "suite_name": suite.suite_name,
            "version": suite.version,
            "configuration": {
                "judge_provider": provider_name,
                "judge_model": getattr(self.judge_service.provider, "default_model", "unknown"),
                "reverse_order": reverse_order
            },
            "case_count": len(suite.cases),
            "successful_cases": successful_count,
            "failed_cases": failed_count,
            "per_case_verdicts": results,
            "aggregate_metrics": {
                "model_a_wins": model_a_wins,
                "model_b_wins": model_b_wins,
                "ties": ties,
                "model_a_win_rate": model_a_win_rate,
                "model_b_win_rate": model_b_win_rate,
                "tie_rate": tie_rate,
                "mean_score_a": mean_score_a,
                "mean_score_b": mean_score_b,
                "mean_confidence": mean_confidence,
                "failed_evaluations": failed_count
            },
            "token_usage": {
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "total_tokens": total_total_tokens
            },
            "latency": {
                "total_ms": total_latency,
                "mean_ms": mean_latency
            }
        }

        return report
