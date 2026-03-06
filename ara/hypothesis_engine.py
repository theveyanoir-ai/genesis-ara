import json
import os
from anthropic import Anthropic

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")

class Hypothesis:
    def __init__(self, id: str, statement: str, testability_score: float, related_papers: list):
        self.id = id
        self.statement = statement
        self.testability_score = testability_score
        self.related_papers = related_papers

    def to_dict(self):
        return {
            "id": self.id,
            "statement": self.statement,
            "testability_score": self.testability_score,
            "related_papers": self.related_papers,
        }

class HypothesisEngine:
    def __init__(self, knowledge_base_path="knowledge/knowledge_base.json", hypotheses_path="output/hypotheses.json", model: str = "claude-3-sonnet-20240229"):
        self.knowledge_base_path = knowledge_base_path
        self.hypotheses_path = hypotheses_path
        self.client = Anthropic(api_key=ANTHROPIC_API_KEY)
        self.model = model
        self.hypotheses = self._load_hypotheses()

    def _load_knowledge_base(self):
        if not os.path.exists(self.knowledge_base_path):
            return {"papers": [], "texts": []}
        with open(self.knowledge_base_path, 'r') as f:
            return json.load(f)

    def _load_hypotheses(self):
        if not os.path.exists(self.hypotheses_path):
            return []
        with open(self.hypotheses_path, 'r') as f:
            data = json.load(f)
            return [Hypothesis(**h) for h in data]

    def _save_hypotheses(self):
        with open(self.hypotheses_path, 'w') as f:
            json.dump([h.to_dict() for h in self.hypotheses], f, indent=4)

    def generate_hypotheses(self, num_hypotheses: int = 1):
        knowledge_base = self._load_knowledge_base()
        prompt = self._construct_prompt(knowledge_base, num_hypotheses)
        
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=1000,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            response_content = message.content[0].text
            print("Raw LLM response:", response_content)
            
            generated_data = json.loads(response_content)
            generated_hypotheses = []
            
            for item in generated_data["hypotheses"]:
                new_id = f"hypothesis_{len(self.hypotheses) + 1:03d}"
                hypothesis = Hypothesis(new_id, item["statement"], item["testability_score"], item["related_papers"].split(", ")) # Assuming comma-separated for now
                self.hypotheses.append(hypothesis)
                generated_hypotheses.append(hypothesis) # Add to a new list to return
            self._save_hypotheses()
            print(f"Generated {len(generated_hypotheses)} hypotheses.")
            return generated_hypotheses
        except Exception as e:
            print(f"Error generating hypotheses: {e}")
            return []

    def _construct_prompt(self, knowledge_base, num_hypotheses):
        papers_str = "\n".join([f"- {p.get('title', 'N/A')}: {p.get('abstract', 'N/A')}" for p in knowledge_base.get("papers", [])])
        texts_str = "\n".join([f"- {t.get('source', 'N/A')}: {t.get('content', 'N/A')}" for t in knowledge_base.get("texts", [])])

        return f"""Based on the following knowledge base about LLM failure modes, identify gaps or interesting avenues for research and generate {num_hypotheses} distinct, testable hypotheses. \n        For each hypothesis, provide a statement, a testability score (0-1.0), and a comma-separated list of related papers/sources from the knowledge base. \n        The output should be a JSON object containing a list of hypotheses. For example:\n        {{\"hypotheses\": [\n            {{\"statement\": \"Hypothesis statement here.\", \"testability_score\": 0.8, \"related_papers\": \"Paper A, Paper B\"}},\n            {{\"statement\": \"Another hypothesis.\", \"testability_score\": 0.7, \"related_papers\": \"Source C\"}}
        ]}}

        Knowledge Base:
        Papers:
        {papers_str}
        
        Texts:
        {texts_str}
        
        Generate {num_hypotheses} hypotheses as a JSON object:"""

if __name__ == "__main__":
    # Ensure you have ANTHROPIC_API_KEY set in your environment
    # Example usage (requires an existing knowledge_base.json with some data)
    engine = HypothesisEngine()
    # First, let's add some dummy knowledge if the KB is empty
    if not os.path.exists("knowledge/knowledge_base.json"):
        dummy_kb = {"papers": [
            {"title": "A Survey of Large Language Model Failure Modes", "abstract": "This paper surveys various failure modes of LLMs, including factual inaccuracies, reasoning errors, and generation of harmful content.", "url": "dummy_url_1"},
            {"title": "The Brittle Base of LLM Reasoning", "abstract": "Examines how subtle changes in prompt phrasing can drastically alter LLM reasoning outcomes.", "url": "dummy_url_2"}
        ],
        "texts": []}
        with open("knowledge/knowledge_base.json", 'w') as f:
            json.dump(dummy_kb, f, indent=4)
    
    hypotheses = engine.generate_hypotheses(num_hypotheses=2)
    print(json.dumps([h.to_dict() for h in engine.hypotheses], indent=4))
