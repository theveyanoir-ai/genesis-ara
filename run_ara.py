import click
from ara.ara_pipeline import ARAPipeline

@click.group()
def main():
    """Autonomous Research Agent (ARA)"""
    pass

pipeline = ARAPipeline()

@main.command()
@click.option('--url', help='URL to ingest (e.g., arXiv abstract or webpage)')
@click.option('--text', help='Raw text to ingest')
@click.option('--source', help='Source identifier for ingested text')
def ingest(url, text, source):
    """Ingest papers or text into the knowledge base."""
    pipeline.ingest_data(url=url, text=text, source=source)

@main.command()
@click.option('--hypothesis-id', help='ID of the hypothesis to test')
@click.option('--dry-run', is_flag=True, help='Design experiments without running them')
def experiment(hypothesis_id, dry_run):
    """Design and run computational experiments."""
    pipeline.design_experiments_only(hypothesis_id=hypothesis_id, dry_run=dry_run)

@main.command()
@click.option('--num-hypotheses', default=1, type=int, help='Number of hypotheses to generate')
def hypothesize(num_hypotheses):
    """Generate testable hypotheses from the knowledge base."""
    pipeline.generate_hypotheses_only(num_hypotheses=num_hypotheses)

@main.command()
@click.option('--experiment-id', help='ID of the experiment to analyze')
def analyze(experiment_id):
    """Analyze experiment results."""
    pipeline.analyze_results_only(experiment_id=experiment_id)

@main.command()
@click.option('--output-path', default='output/paper_draft.md', help='Path to save the generated paper')
def write_paper(output_path):
    """Generate a research paper from findings."""
    pipeline.write_paper_only(output_path=output_path)

@main.command()
@click.option('--num-hypotheses', default=1, type=int, help='Number of hypotheses to generate')
@click.option('--num-experiments-per-hypothesis', default=1, type=int, help='Number of experiments to design per hypothesis')
def full_pipeline(num_hypotheses, num_experiments_per_hypothesis):
    """Run the entire ARA pipeline: ingest -> hypothesize -> design -> run -> analyze -> write."""
    pipeline.run_full_pipeline(num_hypotheses=num_hypotheses, num_experiments_per_hypothesis=num_experiments_per_hypothesis)

if __name__ == '__main__':
    main()
