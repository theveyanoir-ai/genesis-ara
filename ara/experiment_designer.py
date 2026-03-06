import json
import os
from anthropic import Anthropic

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")

class ExperimentSpec:
    def __init__(self, hypothesis_id: str, methodology: str, test_cases: list, success_criteria: str, estimated_cost: float):
        self.hypothesis_id = hypothesis_id
        self.methodology = methodology
        self.test_cases = test_cases
        self.success_criteria = success_criteria
        self.estimated_cost = estimated_cost

    def to_dict(self):
        return {
            "hypothesis_id": self.hypothesis_id,
            "methodology": self.methodology,
            "test_cases": self.test_cases,
            "success_criteria": self.success_criteria,
            "estimated_cost": self.estimated_cost,
        }


class ExperimentDesigner:
    def __init__(self, hypotheses_path="output/hypotheses.json", experiments_path="output/experiments.json", model: str = "claude-3-sonnet-20240229"):
        self.hypotheses_path = hypotheses_path
        self.experiments_path = experiments_path
        self.client = Anthropic(api_key=ANTHROPIC_API_KEY)
        self.model = model
        self.experiments = self._load_experiments()

    def _load_hypotheses(self):
        if not os.path.exists(self.hypotheses_path):
            return []
        with open(self.hypotheses_path, 'r') as f:
            return json.load(f)

    def _load_experiments(self):
        if not os.path.exists(self.experiments_path):
            return []
        with open(self.experiments_path, 'r') as f:
            data = json.load(f)
            return [ExperimentSpec(**e) for e in data]

    def _save_experiments(self):
        with open(self.experiments_path, 'w') as f:
            json.dump([e.to_dict() for e in self.experiments], f, indent=4)

    def design_experiment(self, hypothesis_id: str):
        hypotheses = self._load_hypotheses()
        target_hypothesis = next((h for h in hypotheses if h['id'] == hypothesis_id), None)

        if not target_hypothesis:
            print(f"Hypothesis with ID {hypothesis_id} not found.")
            return None

        prompt = self._construct_prompt(target_hypothesis)
        
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            response_content = message.content[0].text
            print("Raw LLM response:", response_content)
            
            experiment_data = json.loads(response_content)

            new_experiment = ExperimentSpec(
                hypothesis_id=hypothesis_id,
                methodology=experiment_data["methodology"],
                test_cases=experiment_data["test_cases"],
                success_criteria=experiment_data["success_criteria"],
                estimated_cost=experiment_data["estimated_cost"]
            )
            self.experiments.append(new_experiment)
            self._save_experiments()
            print(f"Designed experiment for hypothesis {hypothesis_id}.")
            return new_experiment

        except Exception as e:
            print(f"Error designing experiment: {e}")
            return None

    def _construct_prompt(self, hypothesis):
        return f"""Given the following hypothesis, design a computational experiment to test it. 
        The experiment should be designed to be run using an LLM (e.g., Anthropic Claude). 
        Provide the output as a JSON object with the following structure:
        {{
            "methodology": "Describe the overall approach and LLM setup for the experiment.",
            "test_cases": [
                {{"input": "Test case input prompt 1", "expected_output": "Expected output for test case 1"}},
                {{"input": "Test case input prompt 2", "expected_output": "Expected output for test case 2"}}
            ],
            "success_criteria": "Clearly define what constitutes a successful test of the hypothesis.",
            "estimated_cost": 0.0, // Estimated cost in USD for running the experiment
        }}

        Hypothesis to test:
        Statement: {hypothesis['statement']}
        Related Papers: {', '.join(hypothesis['related_papers'])}

        Design the experiment as a JSON object:"""

if __name__ == "__main__":
    # Example usage
    # Ensure output/hypotheses.json exists with at least one hypothesis
    # For this example, we need a dummy hypothesis in output/hypotheses.json
    dummy_hypotheses = [{
        "id": "hypothesis_001",
        "statement": "LLMs consistently fail at complex multi-step arithmetic problems beyond basic addition and subtraction.",
        "testability_score": 0.9,
        "related_papers": ["Paper A"]
    }]
    if not os.path.exists("output"): os.makedirs("output")
    with open("output/hypotheses.json", 'w') as f:
        json.dump(dummy_hypotheses, f, indent=4)

    designer = ExperimentDesigner()
    designed_experiment = designer.design_experiment("hypothesis_001")
    if designed_experiment:
        print(json.dumps(designed_experiment.to_dict(), indent=4))
