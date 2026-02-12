#!/usr/bin/env python3
"""
Run optimization using AutoRAG's native Evaluator directly.

This is a convenience wrapper that uses AutoRAG's built-in Evaluator
class for users who have AutoRAG installed and prefer the native
interface.

Usage:
    python scripts/run_with_autorag.py \\
        --config config/simple_openai.yaml \\
        --qa_data_path data/qa.parquet \\
        --corpus_data_path data/corpus.parquet \\
        --project_dir ./project_dir

    python scripts/run_with_autorag.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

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
    args = parser.parse_args()

    try:
        from autorag.evaluator import Evaluator
    except ImportError:
        logger.error(
            "AutoRAG is not installed. Install with: pip install 'autorag>=0.3.0'"
        )
        sys.exit(1)

    logger.info("Starting optimization trial using AutoRAG's native Evaluator")

    evaluator = Evaluator(
        qa_data_path=args.qa_data_path,
        corpus_data_path=args.corpus_data_path,
        project_dir=args.project_dir,
    )

    evaluator.start_trial(
        yaml_path=args.config,
        skip_validation=args.skip_validation,
    )

    logger.info("Trial complete! Results at: %s", args.project_dir)


if __name__ == "__main__":
    main()
