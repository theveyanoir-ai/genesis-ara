import json
import os
from anthropic import Anthropic

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")

class PaperWriter:
    def __init__(self, hypotheses_path="output/hypotheses.json", experiments_path="output/experiments.json",
                 findings_path="output/findings.json", output_dir="output", model: str = "claude-3-opus-20240229"):
        self.hypotheses_path = hypotheses_path
        self.experiments_path = experiments_path
        self.findings_path = findings_path
        self.output_dir = output_dir
        self.client = Anthropic(api_key=ANTHROPIC_API_KEY)
        self.model = model
        os.makedirs(self.output_dir, exist_ok=True)

    def _load_data(self, path):
        if not os.path.exists(path):
            return []
        with open(path, 'r') as f:
            return json.load(f)

    def write_paper(self, paper_title: str = "Autonomous Research on LLM Failure Modes"):
        hypotheses = self._load_data(self.hypotheses_path)
        experiments = self._load_data(self.experiments_path)
        findings = self._load_data(self.findings_path)

        if not hypotheses or not experiments or not findings:
            print("Insufficient data to write a paper. Please generate hypotheses, design experiments, and analyze results first.")
            return None

        prompt = self._construct_prompt(paper_title, hypotheses, experiments, findings)
        
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=4000, # Increased max tokens for a detailed paper
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            paper_content = message.content[0].text
            
            output_path = os.path.join(self.output_dir, "paper_draft.md")
            with open(output_path, 'w') as f:
                f.write(paper_content)
            print(f"Research paper drafted and saved to {output_path}")
            return output_path

        except Exception as e:
            print(f"Error writing paper: {e}")
            return None

    def _construct_prompt(self, paper_title, hypotheses, experiments, findings):
        hypo_str = "\n".join([f"- Hypothesis ID: {h['id']}\n  Statement: {h['statement']}\n  Testability: {h['testability_score']}\n  Related Papers: {h['related_papers']}" for h in hypotheses])
        
        exp_str = "\n".join([f"- Hypothesis ID: {e['hypothesis_id']}\n  Methodology: {e['methodology']}\n  Test Cases: {len(e['test_cases'])} cases\n  Success Criteria: {e['success_criteria']}\n  Estimated Cost: ${e['estimated_cost']}" for e in experiments])

        find_str = "\n".join([f"- Experiment ID: {f['experiment_id']}\n  Total Tests: {f['total_tests']}\n  Passed: {f['passed_tests']}\n  Fail Rate: {f['fail_rate']:.2f}\n  Failure Patterns: {f['failure_patterns']}" for f in findings])

        return f"""You are an expert AI researcher. Your task is to write a comprehensive research paper based on the provided hypotheses, experiment designs, and findings from an autonomous research agent (ARA).
        
        The paper should be titled: "{paper_title}"
        It should follow a standard academic structure: Abstract, Introduction, Related Work, Methodology, Results, Discussion, Conclusion.
        The paper should be at least 1500 words and be compelling and insightful, even if the underlying experiments are simplified.
        Focus on the domain of LLM Failure Modes.

        --- Manuscript Data ---

        Hypotheses Generated:
        {hypo_str}

        Experiments Designed:
        {exp_str}

        Analysis Findings:
        {find_str}

        --- End Manuscript Data ---

        Please generate the full research paper in Markdown format. Emphasize the significance of autonomous research and the insights gained into LLM failure modes. Make it sound like a real, publishable scientific paper.
        Start with the title and abstract, then follow with the sections specified. Ensure logical flow and coherence."""

if __name__ == "__main__":
    # Dummy data for demonstration
    if not os.path.exists("output"): os.makedirs("output")
    with open("output/hypotheses.json", 'w') as f:
        json.dump([{"id": "hypothesis_001", "statement": "LLMs struggle with complex multi-step arithmetic.", "testability_score": 0.8, "related_papers": ["Paper A"]}], f, indent=4)
    with open("output/experiments.json", 'w') as f:
        json.dump([{"hypothesis_id": "hypothesis_001", "methodology": "Prompt LLM with arithmetic problems.", "test_cases": [{}], "success_criteria": "90% accuracy", "estimated_cost": 0.1}], f, indent=4)
    with open("output/findings.json", 'w') as f:
        json.dump([{"experiment_id": "hypothesis_001", "total_tests": 10, "passed_tests": 3, "fail_rate": 0.7, "failure_patterns": "Consistent errors in multiplication.", "confidence_interval": "N/A"}], f, indent=4)

    writer = PaperWriter()
    writer.write_paper()
