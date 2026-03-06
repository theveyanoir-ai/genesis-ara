import json
import os
import click

from ara.ingester import Ingester
from ara.hypothesis_engine import HypothesisEngine
from ara.experiment_designer import ExperimentDesigner
from ara.experiment_runner import ExperimentRunner
from ara.results_analyzer import ResultsAnalyzer
from ara.paper_writer import PaperWriter

OUTPUT_DIR = "output"
KNOWLEDGE_DIR = "knowledge"

class ARAPipeline:
    def __init__(self):
        self.ingester = Ingester(kb_path=os.path.join(KNOWLEDGE_DIR, "knowledge_base.json"))
        self.hypothesis_engine = HypothesisEngine(
            knowledge_base_path=os.path.join(KNOWLEDGE_DIR, "knowledge_base.json"),
            hypotheses_path=os.path.join(OUTPUT_DIR, "hypotheses.json")
        )
        self.experiment_designer = ExperimentDesigner(
            hypotheses_path=os.path.join(OUTPUT_DIR, "hypotheses.json"),
            experiments_path=os.path.join(OUTPUT_DIR, "experiments.json")
        )
        self.experiment_runner = ExperimentRunner(
            experiments_path=os.path.join(OUTPUT_DIR, "experiments.json"),
            results_path=os.path.join(OUTPUT_DIR, "experiment_results.json")
        )
        self.results_analyzer = ResultsAnalyzer(
            results_path=os.path.join(OUTPUT_DIR, "experiment_results.json"),
            findings_path=os.path.join(OUTPUT_DIR, "findings.json")
        )
        self.paper_writer = PaperWriter(
            hypotheses_path=os.path.join(OUTPUT_DIR, "hypotheses.json"),
            experiments_path=os.path.join(OUTPUT_DIR, "experiments.json"),
            findings_path=os.path.join(OUTPUT_DIR, "findings.json"),
            output_dir=OUTPUT_DIR
        )
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        os.makedirs(KNOWLEDGE_DIR, exist_ok=True)

    def run_full_pipeline(self, num_hypotheses: int = 1, num_experiments_per_hypothesis: int = 1):
        click.echo("Starting full ARA pipeline...")

        # 1. Ingest (ensure initial knowledge base is populated - handled by Ingester init now)
        click.echo("Ensuring knowledge base is initialized with seed papers...")
        # Force load to ensure seeding happens if KB is empty
        _ = self.ingester._load_knowledge_base()

        # 2. Hypothesize
        click.echo(f"Generating {num_hypotheses} hypotheses...")
        generated_hypotheses = self.hypothesis_engine.generate_hypotheses(num_hypotheses)
        if not generated_hypotheses:
            click.echo("No hypotheses generated. Exiting.")
            return
        click.echo(f"Generated hypotheses: {[h.id for h in generated_hypotheses]}")

        for hypothesis in generated_hypotheses:
            click.echo(f"Processing hypothesis: {hypothesis.id}")
            # 3. Design Experiments
            for i in range(num_experiments_per_hypothesis):
                click.echo(f"Designing experiment {i+1}/{num_experiments_per_hypothesis} for {hypothesis.id}...")
                designed_experiment = self.experiment_designer.design_experiment(hypothesis.id)
                if designed_experiment:
                    click.echo(f"Experiment designed: {designed_experiment.hypothesis_id}")

                    # 4. Run Experiments
                    click.echo(f"Running experiment for {designed_experiment.hypothesis_id}...")
                    experiment_results = self.experiment_runner.run_experiment(designed_experiment.hypothesis_id)
                    if experiment_results:
                        click.echo(f"Experiment results recorded for {designed_experiment.hypothesis_id}")
                        
                        # 5. Analyze Results
                        click.echo(f"Analyzing results for {designed_experiment.hypothesis_id}...")
                        findings = self.results_analyzer.analyze_results(designed_experiment.hypothesis_id)
                        if findings:
                            click.echo(f"Findings generated for {designed_experiment.hypothesis_id}: {findings}")

        # 6. Write Paper
        click.echo("Drafting research paper...")
        paper_path = self.paper_writer.write_paper()
        if paper_path:
            click.echo(f"Full pipeline complete. Research paper drafted at: {paper_path}")
        else:
            click.echo("Failed to draft research paper.")

    def ingest_data(self, url: str = None, text: str = None, source: str = None):
        if url:
            self.ingester.ingest_url(url)
        elif text and source:
            self.ingester.ingest_text(text, source)
        else:
            click.echo("Please provide either --url or --text and --source for ingestion.")

    def generate_hypotheses_only(self, num_hypotheses: int = 1):
        click.echo(f"Generating {num_hypotheses} hypotheses...")
        generated_hypotheses = self.hypothesis_engine.generate_hypotheses(num_hypotheses)
        if generated_hypotheses:
            click.echo(f"Generated hypotheses: {[h.id for h in generated_hypotheses]}")
            for h in generated_hypotheses:
                # Save individual hypothesis to output directory for demo
                with open(os.path.join(OUTPUT_DIR, f'{h.id}.json'), 'w') as f:
                    json.dump(h.to_dict(), f, indent=4)
        else:
            click.echo("No hypotheses generated.")

    def design_experiments_only(self, hypothesis_id: str, dry_run: bool = False):
        click.echo(f"Designing experiment for hypothesis {hypothesis_id} (dry_run={dry_run})...")
        designed_experiment = self.experiment_designer.design_experiment(hypothesis_id)
        if designed_experiment:
            if dry_run:
                click.echo(f"Dry run: Experiment designed for {hypothesis_id}. Not running.")
            else:
                click.echo(f"Experiment designed: {designed_experiment.hypothesis_id}")
                # Save individual experiment design to output directory for demo
                with open(os.path.join(OUTPUT_DIR, f'experiment_{designed_experiment.hypothesis_id}.json'), 'w') as f:
                    json.dump(designed_experiment.to_dict(), f, indent=4)
        else:
            click.echo(f"Failed to design experiment for hypothesis {hypothesis_id}.")

    def analyze_results_only(self, experiment_id: str):
        click.echo(f"Analyzing results for experiment {experiment_id}...")
        findings = self.results_analyzer.analyze_results(experiment_id)
        if findings:
            click.echo(f"Findings generated for {experiment_id}: {findings}")
            # Save individual findings to output directory for demo
            with open(os.path.join(OUTPUT_DIR, f'findings_{experiment_id}.json'), 'w') as f:
                json.dump(findings, f, indent=4)
        else:
            click.echo(f"Failed to analyze results for experiment {experiment_id}.")

    def write_paper_only(self, output_path: str = os.path.join(OUTPUT_DIR, "paper_draft.md")):
        click.echo(f"Drafting research paper to {output_path}...")
        paper_path = self.paper_writer.write_paper(paper_title="Autonomous Research on LLM Failure Modes")
        if paper_path:
            click.echo(f"Research paper drafted at: {paper_path}")
        else:
            click.echo("Failed to draft research paper.")
