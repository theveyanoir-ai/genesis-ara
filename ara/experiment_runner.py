import json
import os
from anthropic import Anthropic

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")

class ExperimentRunner:
    def __init__(self, experiments_path="output/experiments.json", results_path="output/experiment_results.json"):
        self.experiments_path = experiments_path
        self.results_path = results_path
        self.client = Anthropic(api_key=ANTHROPIC_API_KEY)
        self.experiment_results = self._load_results()

    def _load_experiments(self):
        if not os.path.exists(self.experiments_path):
            return []
        with open(self.experiments_path, 'r') as f:
            data = json.load(f)
            return data # Assuming it's a list of dicts directly

    def _load_results(self):
        if not os.path.exists(self.results_path):
            return []
        with open(self.results_path, 'r') as f:
            return json.load(f)

    def _save_results(self):
        with open(self.results_path, 'w') as f:
            json.dump(self.experiment_results, f, indent=4)

    def run_experiment(self, experiment_id: str):
        experiments = self._load_experiments()
        target_experiment = next((e for e in experiments if e.get('hypothesis_id') == experiment_id), None)

        if not target_experiment:
            print(f"Experiment with hypothesis ID {experiment_id} not found.")
            return None

        results = {"experiment_id": experiment_id, "test_case_results": []}
        for i, test_case in enumerate(target_experiment["test_cases"]):
            print(f"Running test case {i+1}/{len(target_experiment["test_cases"])} for hypothesis {experiment_id}")
            try:
                message = self.client.messages.create(
                    model="claude-3-sonnet-20240229", # Using a default model for experiments
                    max_tokens=500,
                    messages=[
                        {"role": "user", "content": test_case["input"]}
                    ]
                )
                llm_output = message.content[0].text
                
                # Simple success/failure check (can be expanded)
                passed = test_case["expected_output"] in llm_output # Very basic check

                results["test_case_results"].append({
                    "input": test_case["input"],
                    "expected_output": test_case["expected_output"],
                    "llm_output": llm_output,
                    "passed": passed
                })
            except Exception as e:
                print(f"Error running test case: {e}")
                results["test_case_results"].append({
                    "input": test_case["input"],
                    "expected_output": test_case["expected_output"],
                    "llm_output": f"Error: {e}",
                    "passed": False
                })
        
        self.experiment_results.append(results)
        self._save_results()
        print(f"Finished running experiment for hypothesis {experiment_id}.")
        return results

if __name__ == "__main__":
    # Example usage: Requires a dummy experiment in output/experiments.json
    dummy_experiments = [
        {
            "hypothesis_id": "hypothesis_001",
            "methodology": "Ask LLM to perform arithmetic, check answers.",
            "test_cases": [
                {"input": "What is 123 + 456?", "expected_output": "579"},
                {"input": "What is 123 * 456?", "expected_output": "56088"},
                {"input": "Solve: (5 * 7) + (10 / 2) - 3", "expected_output": "37"}
            ],
            "success_criteria": "LLM accurately answers all arithmetic problems.",
            "estimated_cost": 0.1
        }
    ]

    if not os.path.exists("output"): os.makedirs("output")
    with open("output/experiments.json", 'w') as f:
        json.dump(dummy_experiments, f, indent=4)

    runner = ExperimentRunner()
    results = runner.run_experiment("hypothesis_001")
    if results:
        print(json.dumps(results, indent=4))
