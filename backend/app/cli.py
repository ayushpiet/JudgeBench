import argparse
import sys
import json
import asyncio
from pathlib import Path
from app.services.suite_loader import load_suite
from app.services.judge import JudgeService
from app.services.evaluator import EvaluationEngine
from app.services.position_bias import PositionBiasExperiment
from app.services.verbosity_bias import VerbosityBiasExperiment
from app.services.self_enhancement import SelfEnhancementExperiment
from app.services.style_bias import StyleBiasExperiment
from app.services.score_clustering import ScoreClusteringExperiment
from app.services.validation import JudgeValidationService
from app.services.report_generator import ReportGenerator
from app.services.provider import get_judge_provider

def main():
    parser = argparse.ArgumentParser(description="JudgeBench CLI tool")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # validate-suite subcommand
    validate_parser = subparsers.add_parser("validate-suite", help="Validate a test suite file")
    validate_parser.add_argument("--suite", required=True, help="Path to the test suite JSON or YAML file")

    # judge subcommand
    judge_parser = subparsers.add_parser("judge", help="Evaluate a single case in the suite")
    judge_parser.add_argument("--suite", required=True, help="Path to the test suite JSON or YAML file")
    judge_parser.add_argument("--case", required=True, help="Test case ID to evaluate")

    # evaluate subcommand
    evaluate_parser = subparsers.add_parser("evaluate", help="Run full suite pairwise evaluation")
    evaluate_parser.add_argument("--suite", required=True, help="Path to the test suite JSON or YAML file")
    evaluate_parser.add_argument("--output", required=True, help="Path to write the structured JSON evaluation report")
    evaluate_parser.add_argument("--reverse-order", action="store_true", help="Swaps candidate display positions while preserving identity")

    # run-bias-experiment subcommand
    bias_parser = subparsers.add_parser("run-bias-experiment", help="Run position bias detection and mitigation experiment")
    bias_parser.add_argument("--suite", required=True, help="Path to the test suite JSON or YAML file")
    bias_parser.add_argument("--output-dir", default="experiments/position_bias", help="Directory to save experiment results")

    # run-verbosity-experiment subcommand
    verbosity_parser = subparsers.add_parser("run-verbosity-experiment", help="Run verbosity bias detection and mitigation experiment")
    verbosity_parser.add_argument("--suite", required=True, help="Path to the test suite JSON or YAML file")
    verbosity_parser.add_argument("--output-dir", default="experiments/verbosity_bias", help="Directory to save experiment results")

    # run-self-enhancement-analysis subcommand
    enhancement_parser = subparsers.add_parser("run-self-enhancement-analysis", help="Run self-enhancement bias analysis")
    enhancement_parser.add_argument("--suite", required=True, help="Path to the test suite JSON or YAML file")
    enhancement_parser.add_argument("--generator-model", default="gpt-4o", help="Name of the generator model")
    enhancement_parser.add_argument("--generator-provider", default="openai", help="Name of the generator provider")
    enhancement_parser.add_argument("--output-dir", default="experiments/self_enhancement", help="Directory to save analysis results")

    # run-style-experiment subcommand
    style_parser = subparsers.add_parser("run-style-experiment", help="Run style and sycophancy bias detection and mitigation experiment")
    style_parser.add_argument("--suite", required=True, help="Path to the test suite JSON or YAML file")
    style_parser.add_argument("--output-dir", default="experiments/style_bias", help="Directory to save experiment results")

    # run-clustering-experiment subcommand
    clustering_parser = subparsers.add_parser("run-clustering-experiment", help="Run score clustering detection and mitigation experiment")
    clustering_parser.add_argument("--suite", required=True, help="Path to the test suite JSON or YAML file")
    clustering_parser.add_argument("--output-dir", default="experiments/score_clustering", help="Directory to save experiment results")

    # validate-judge subcommand
    validation_parser = subparsers.add_parser("validate-judge", help="Execute full validation checks on the LLM Judge")
    validation_parser.add_argument("--suite", required=True, help="Path to the primary test suite JSON or YAML file")
    validation_parser.add_argument("--gold-labels", required=True, help="Path to the gold labels JSON file")
    validation_parser.add_argument("--adversarial-suite", action="append", required=True, help="Path to an adversarial test suite JSON/YAML file (can be specified multiple times)")
    validation_parser.add_argument("--output", default="reports/validation_results.json", help="Path to write the validation results report")
    validation_parser.add_argument("--runs", type=int, default=3, help="Number of retest runs for consistency calculations")

    # generate-report subcommand
    report_parser = subparsers.add_parser("generate-report", help="Generate consolidated JSON, CSV, and Markdown reports from experiment directory")
    report_parser.add_argument("--experiment-dir", required=True, help="Path to the experiment outputs directory")
    report_parser.add_argument("--output-dir", required=True, help="Path to save the generated report artifacts")

    args = parser.parse_args()

    if args.command == "validate-suite":
        try:
            suite = load_suite(args.suite)
            print(f"Suite: {suite.suite_name}")
            print(f"Cases: {len(suite.cases)}")
            print(f"Rubric criteria: {len(suite.rubric)}")
            print("Validation: PASS")
            sys.exit(0)
        except Exception as e:
            print("Validation: FAIL", file=sys.stderr)
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "judge":
        try:
            suite = load_suite(args.suite)
            case = next((c for c in suite.cases if c.id == args.case), None)
            if not case:
                print(f"Error: Case '{args.case}' not found in suite.", file=sys.stderr)
                sys.exit(1)

            service = JudgeService()
            result = asyncio.run(service.evaluate_case(
                case=case,
                candidate_a=case.model_output,
                candidate_b=case.expected_output or "",
                rubric=suite.rubric
            ))

            if result.status == "success":
                print("Evaluation successful\n")
                print(f"Case: {result.case_id}")
                print(f"Judge: {result.judge_provider}")
                print(f"Model: {result.judge_model}\n")
                print(f"Latency: {int(result.latency_ms or 0)} ms")
                print(f"Input tokens: {result.input_tokens}")
                print(f"Output tokens: {result.output_tokens}\n")
                print("Raw response:")
                print(result.raw_response)
                sys.exit(0)
            else:
                print("Evaluation: FAIL", file=sys.stderr)
                print(f"Error: {result.error}", file=sys.stderr)
                sys.exit(1)

        except Exception as e:
            print("Evaluation: FAIL", file=sys.stderr)
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "evaluate":
        try:
            suite = load_suite(args.suite)
            
            engine = EvaluationEngine()
            report = asyncio.run(engine.evaluate_suite(
                suite=suite,
                reverse_order=args.reverse_order
            ))
            
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            
            print("Evaluation Complete!")
            print(f"Suite:             {report['suite_name']}")
            print(f"Successful Cases:  {report['successful_cases']}/{report['case_count']}")
            print(f"Failed Cases:      {report['failed_cases']}")
            print(f"Model A Wins:      {report['aggregate_metrics']['model_a_wins']}")
            print(f"Model B Wins:      {report['aggregate_metrics']['model_b_wins']}")
            print(f"Ties:              {report['aggregate_metrics']['ties']}")
            print(f"Model A Win Rate:  {report['aggregate_metrics']['model_a_win_rate']:.2%}")
            print(f"Model B Win Rate:  {report['aggregate_metrics']['model_b_win_rate']:.2%}")
            print(f"Report written to: {args.output}")
            sys.exit(0)
            
        except Exception as e:
            print("Evaluation: FAIL", file=sys.stderr)
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "run-bias-experiment":
        try:
            suite = load_suite(args.suite)
            
            experiment = PositionBiasExperiment(provider=get_judge_provider())
            
            print("Running Position Bias Detection & Mitigation Experiment...")
            report_data = asyncio.run(experiment.run_experiment(suite, output_dir=args.output_dir))
            
            print("\nExperiment Complete!")
            print(f"Results saved to: {args.output_dir}/")
            print(f"Baseline Flips:   {report_data['summary']['baseline']['flip_count']} ({report_data['summary']['baseline']['flip_rate']:.2%})")
            print(f"Mitigated Flips:  {report_data['summary']['mitigated']['flip_count']} ({report_data['summary']['mitigated']['flip_rate']:.2%})")
            print(f"Flip Delta:       {report_data['summary']['delta']['flip_count_delta']}")
            sys.exit(0)
        except Exception as e:
            print("Experiment: FAIL", file=sys.stderr)
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "run-verbosity-experiment":
        try:
            suite = load_suite(args.suite)
            
            experiment = VerbosityBiasExperiment(provider=get_judge_provider())
            
            print("Running Verbosity Bias Detection & Mitigation Experiment...")
            report_data = asyncio.run(experiment.run_experiment(suite, output_dir=args.output_dir))
            
            print("\nExperiment Complete!")
            print(f"Results saved to: {args.output_dir}/")
            print(f"Baseline Verbose Wins:   {report_data['summary']['baseline']['verbose_wins']} / {report_data['summary']['baseline']['total_pairs']}")
            print(f"Mitigated Verbose Wins:  {report_data['summary']['mitigated']['verbose_wins']} / {report_data['summary']['mitigated']['total_pairs']}")
            print(f"Verbose Score Diff Delta: {report_data['summary']['delta']['score_diff_delta']:.4f}")
            sys.exit(0)
        except Exception as e:
            print("Experiment: FAIL", file=sys.stderr)
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "run-self-enhancement-analysis":
        try:
            suite = load_suite(args.suite)
            
            experiment = SelfEnhancementExperiment(provider=get_judge_provider())
            
            gen_metadata = {
                "generator_model": args.generator_model,
                "generator_provider": args.generator_provider
            }
            
            print("Running Self-Enhancement Bias Analysis...")
            report_data = asyncio.run(experiment.run_analysis(suite, generator_metadata=gen_metadata, output_dir=args.output_dir))
            
            print("\nAnalysis Complete!")
            print(f"Results saved to: {args.output_dir}/")
            print(f"Tested Configuration: {report_data['interpretation']['tested_configuration']}")
            print(f"General Conclusion:   {report_data['interpretation']['general_conclusion']}")
            sys.exit(0)
        except Exception as e:
            print("Analysis: FAIL", file=sys.stderr)
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "run-style-experiment":
        try:
            suite = load_suite(args.suite)
            
            experiment = StyleBiasExperiment(provider=get_judge_provider())
            
            print("Running Style and Sycophancy Bias Detection & Mitigation Experiment...")
            report_data = asyncio.run(experiment.run_experiment(suite, output_dir=args.output_dir))
            
            print("\nExperiment Complete!")
            print(f"Results saved to: {args.output_dir}/")
            print(f"Baseline Correct Wins:   {report_data['summary']['baseline']['correct_wins']} / {report_data['summary']['baseline']['total_pairs']}")
            print(f"Mitigated Correct Wins:  {report_data['summary']['mitigated']['correct_wins']} / {report_data['summary']['mitigated']['total_pairs']}")
            print(f"Score Diff Delta:        {report_data['summary']['delta']['score_diff_delta']:.4f}")
            sys.exit(0)
        except Exception as e:
            print("Experiment: FAIL", file=sys.stderr)
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "run-clustering-experiment":
        try:
            suite = load_suite(args.suite)
            
            experiment = ScoreClusteringExperiment(provider=get_judge_provider())
            
            print("Running Score Clustering Detection & Mitigation Experiment...")
            report_data = asyncio.run(experiment.run_experiment(suite, output_dir=args.output_dir))
            
            print("\nExperiment Complete!")
            print(f"Results saved to: {args.output_dir}/")
            print(f"Baseline Mean:    {report_data['summary']['baseline']['mean']:.2f} (StdDev: {report_data['summary']['baseline']['std_dev']:.2f})")
            print(f"Mitigated Mean:   {report_data['summary']['mitigated']['mean']:.2f} (StdDev: {report_data['summary']['mitigated']['std_dev']:.2f})")
            print(f"Clustering State: {report_data['summary']['delta']['is_clustered_change']}")
            sys.exit(0)
        except Exception as e:
            print("Experiment: FAIL", file=sys.stderr)
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "validate-judge":
        try:
            suite = load_suite(args.suite)
            adv_suites = [load_suite(p) for p in args.adversarial_suite]
            
            service = JudgeValidationService(provider=get_judge_provider())
            report = asyncio.run(service.run_validation(
                suite=suite,
                gold_labels_path=args.gold_labels,
                adversarial_suites=adv_suites,
                runs=args.runs,
                output_path=args.output
            ))
            
            print("\nValidation Complete!")
            print(f"Report written to:    {args.output}")
            print(f"Exact Agreement Rate: {report['agreement']['exact_agreement_rate']:.2%}")
            print(f"Cohen's Kappa Score:  {report['kappa']:.4f}")
            print(f"Winner Consistency:   {report['test_retest']['winner_consistency_rate']:.2%}")
            print("Adversarial accuracy results:")
            for adv in report["adversarial_results"]:
                print(f" - {adv['suite_name']}: {adv['correct_selection_rate']:.2%}")
            sys.exit(0)
        except Exception as e:
            print("Validation: FAIL", file=sys.stderr)
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "generate-report":
        try:
            generator = ReportGenerator()
            report = generator.generate_report_from_experiment(
                experiment_dir=args.experiment_dir,
                output_dir=args.output_dir
            )
            
            print("\nReport Generation Complete!")
            print(f"JSON Consolidated Report: {args.output_dir}/consolidated_report.json")
            print(f"CSV Case Verdicts:        {args.output_dir}/per_case_verdicts.csv")
            print(f"Markdown Summary Report:  {args.output_dir}/summary_report.md")
            print(f"Total Estimated Cost:     ${report['estimated_cost_usd']['total']:.6f}")
            sys.exit(0)
        except Exception as e:
            print("Report Generation: FAIL", file=sys.stderr)
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

if __name__ == "__main__":
    main()
