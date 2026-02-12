#!/usr/bin/env python3
"""
Run a RAG pipeline optimization trial.

Evaluates all module combinations defined in the YAML configuration
against the provided QA evaluation dataset and corpus.  Produces a
trial directory with per-node results and a summary of the best
modules.

Usage:
    python scripts/run_optimization.py \\
        --config config/simple_openai.yaml \\
        --qa_data_path data/qa.parquet \\
        --corpus_data_path data/corpus.parquet \\
        --project_dir ./project_dir

    python scripts/run_optimization.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.evaluator import PipelineEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to pipeline YAML configuration file.",
    )
    parser.add_argument(
        "--qa_data_path",
        type=str,
        required=True,
        help="Path to QA evaluation parquet file.",
    )
    parser.add_argument(
        "--corpus_data_path",
        type=str,
        required=True,
        help="Path to corpus parquet file.",
    )
    parser.add_argument(
        "--project_dir",
        type=str,
        default="./project_dir",
        help="Output directory for trial results (default: ./project_dir).",
    )
    parser.add_argument(
        "--skip_validation",
        action="store_true",
        help="Skip pre-trial validation step.",
    )
    parser.add_argument(
        "--skip_ingest",
        action="store_true",
        help="Skip data ingestion (use if indexes already exist).",
    )
    args = parser.parse_args()

    logger.info("Starting RAG pipeline optimization trial")
    logger.info("  Config:      %s", args.config)
    logger.info("  QA data:     %s", args.qa_data_path)
    logger.info("  Corpus data: %s", args.corpus_data_path)
    logger.info("  Project dir: %s", args.project_dir)

    evaluator = PipelineEvaluator(
        qa_data_path=args.qa_data_path,
        corpus_data_path=args.corpus_data_path,
        project_dir=args.project_dir,
    )

    trial_dir = evaluator.start_trial(
        yaml_path=args.config,
        skip_validation=args.skip_validation,
        full_ingest=not args.skip_ingest,
    )

    logger.info("Trial complete! Results at: %s", trial_dir)


if __name__ == "__main__":
    main()
