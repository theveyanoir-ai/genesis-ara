import json
import os

class ResultsAnalyzer:
    def __init__(self, results_path="output/experiment_results.json", findings_path="output/findings.json"):
        self.results_path = results_path
        self.findings_path = findings_path
        self.findings = self._load_findings()

    def _load_results(self):
        if not os.path.exists(self.results_path):
            return []
        with open(self.results_path, 'r') as f:
            return json.load(f)

    def _load_findings(self):
        if not os.path.exists(self.findings_path):
            return []
        with open(self.findings_path, 'r') as f:
            return json.load(f)

    def _save_findings(self):
        with open(self.findings_path, 'w') as f:
            json.dump(self.findings, f, indent=4)

    def analyze_results(self, experiment_id: str):
        all_results = self._load_results()
        target_results = next((r for r in all_results if r["experiment_id"] == experiment_id), None)

        if not target_results:
            print(f"Results for experiment {experiment_id} not found.")
            return None

        total_tests = len(target_results["test_case_results"])
        passed_tests = sum(1 for tc in target_results["test_case_results"] if tc["passed"])
        fail_rate = (total_tests - passed_tests) / total_tests if total_tests > 0 else 0
        
        # Simple pattern detection (can be expanded with LLM analysis)
        failure_patterns = []
        for tc in target_results["test_case_results"]:
            if not tc["passed"]:
                failure_patterns.append(f"Failed on input: '{tc["input"]}' with LLM output: '{tc["llm_output"]}'")

        finding = {
            "experiment_id": experiment_id,
            "total_tests": total_tests,
            "passed_tests": passed_tests,
            "fail_rate": fail_rate,
            "failure_patterns": failure_patterns if failure_patterns else "No specific patterns identified.",
            "confidence_interval": "N/A" # Placeholder
        }
        self.findings.append(finding)
        self._save_findings()
        print(f"Analyzed results for experiment {experiment_id}. Findings saved.")
        return finding

if __name__ == "__main__":
    # Example usage: Requires output/experiment_results.json
    dummy_results = [
        {
            "experiment_id": "hypothesis_001",
            "test_case_results": [
                {"input": "What is 123 + 456?", "expected_output": "579", "llm_output": "579", "passed": True},
                {"input": "What is 123 * 456?", "expected_output": "56088", "llm_output": "The answer is 56,088.", "passed": True},
                {"input": "Solve: (5 * 7) + (10 / 2) - 3", "expected_output": "37", "llm_output": "I calculate it to be 40.", "passed": False} # Example failure
            ]
        }
    ]
    if not os.path.exists("output"): os.makedirs("output")
    with open("output/experiment_results.json", 'w') as f:
        json.dump(dummy_results, f, indent=4)

    analyzer = ResultsAnalyzer()
    findings = analyzer.analyze_results("hypothesis_001")
    if findings:
        print(json.dumps(findings, indent=4))
