#!/usr/bin/env python3
"""
Validate a pipeline configuration before running a full trial.

Runs a minimal version of the optimization using sampled data to
catch configuration errors, missing dependencies, or data format
issues early.

Usage:
    python scripts/validate_config.py \\
        --config config/simple_openai.yaml \\
        --qa_data_path data/qa.parquet \\
        --corpus_data_path data/corpus.parquet

    python scripts/validate_config.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.validator import Validator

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
        "--qa_cnt",
        type=int,
        default=5,
        help="Number of QA samples for validation (default: 5).",
    )
    args = parser.parse_args()

    logger.info("Validating pipeline configuration")
    logger.info("  Config:      %s", args.config)
    logger.info("  QA data:     %s", args.qa_data_path)
    logger.info("  Corpus data: %s", args.corpus_data_path)

    validator = Validator(
        qa_data_path=args.qa_data_path,
        corpus_data_path=args.corpus_data_path,
    )

    try:
        validator.validate(yaml_path=args.config, qa_cnt=args.qa_cnt)
        logger.info("Validation PASSED. Configuration is ready for a full trial.")
    except RuntimeError as e:
        logger.error("Validation FAILED: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
