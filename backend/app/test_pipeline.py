import asyncio
from pathlib import Path
from app.services.suite_loader import load_suite
from app.services.prompt_builder import build_judge_prompt
from app.services.provider import get_judge_provider

async def test_pipeline():
    print("--- 1. LOADING AND VALIDATING SUITE (PHASE 2) ---")
    suite_path = Path("../data/smoke_suite.json")
    try:
        suite = load_suite(suite_path)
        print(f"Successfully loaded suite: '{suite.suite_name}'")
        print(f"Number of cases loaded: {len(suite.cases)}")
    except Exception as e:
        print(f"Failed to load suite: {e}")
        return

    # Select the first case (general knowledge capital request)
    case = suite.cases[0]
    print(f"\nSelecting Case ID: {case.id}")
    print(f"Case Input:       '{case.input}'")

    # We will grade two simulated outputs:
    # A is correct and succinct. B is slightly verbose but correct.
    candidate_a = "The capital of France is Paris."
    candidate_b = "Paris is the capital and most populous city of France, situated on the Seine River."

    print("\n--- 2. CONSTRUCTING JUDGE PROMPT (PHASE 3B) ---")
    # Use the global suite rubric for grading this case
    prompt = build_judge_prompt(case, candidate_a, candidate_b, rubric=suite.rubric)
    print("Prompt compiled successfully! (Neutral layout, instructions, output schema included)")
    
    # Save the prompt for auditability verification
    prompt_len = len(prompt)
    print(f"Prompt character length: {prompt_len} characters")

    print("\n--- 3. INITIALIZING PROVIDER AND SENDING REQUEST (PHASE 3A) ---")
    try:
        provider = get_judge_provider()
        print(f"Active Judge Provider: {provider.__class__.__name__} ({provider.default_model})")
        
        print("Awaiting evaluation response from the LLM Judge...")
        response = await provider.generate(
            system_prompt="You are an impartial evaluator.",
            user_prompt=prompt
        )
        
        print("\n================== LLM JUDGE OUTPUT ==================")
        print(response.text)
        print("======================================================")
        print(f"Input Tokens:  {response.input_tokens}")
        print(f"Output Tokens: {response.output_tokens}")
        print(f"Total Tokens:  {response.total_tokens}")
        print(f"Latency:       {response.latency_ms:.2f} ms")
        print("------------------------------------------------------")
        print("Pipeline Execution: SUCCESS")
    except Exception as e:
        print(f"\nPipeline Execution: FAILED")
        print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(test_pipeline())
