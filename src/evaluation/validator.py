"""
Configuration and data validation.

Runs a minimal version of the full optimization trial using sampled
data to catch configuration errors, missing modules, or data format
issues before committing to a full run.
"""

import logging
import tempfile
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class Validator:
    """Validates YAML config and data compatibility before a full trial.

    The validator samples a small number of QA rows and their
    corresponding corpus entries, then runs a complete mini-trial
    in a temporary directory.

    Args:
        qa_data_path: Path to the QA evaluation parquet file.
        corpus_data_path: Path to the corpus parquet file.
    """

    def __init__(self, qa_data_path: str, corpus_data_path: str) -> None:
        self.qa_data_path = Path(qa_data_path)
        self.corpus_data_path = Path(corpus_data_path)

        if not self.qa_data_path.exists():
            raise FileNotFoundError(f"QA data not found: {self.qa_data_path}")
        if not self.corpus_data_path.exists():
            raise FileNotFoundError(
                f"Corpus data not found: {self.corpus_data_path}"
            )

        self.qa_data = pd.read_parquet(self.qa_data_path)
        self.corpus_data = pd.read_parquet(self.corpus_data_path)
        logger.info(
            "Validator initialized: %d QA rows, %d corpus rows",
            len(self.qa_data),
            len(self.corpus_data),
        )

    def validate(
        self,
        yaml_path: str,
        qa_cnt: int = 5,
        random_state: int = 42,
    ) -> bool:
        """Run a validation trial with sampled data.

        Samples ``qa_cnt`` rows from the QA dataset, filters the corpus
        to only include referenced documents, and runs a full trial in
        a temporary directory.

        Args:
            yaml_path: Path to the pipeline configuration YAML.
            qa_cnt: Number of QA samples for the validation run.
            random_state: Random seed for reproducible sampling.

        Returns:
            ``True`` if validation passes.

        Raises:
            ValueError: If data formats are incompatible.
            RuntimeError: If the mini-trial fails.
        """
        self._validate_data_schema()

        sample_qa = self.qa_data.sample(
            n=min(qa_cnt, len(self.qa_data)),
            random_state=random_state,
        )

        # Extract referenced doc IDs and filter corpus
        referenced_ids = set()
        for gt_list in sample_qa["retrieval_gt"]:
            if isinstance(gt_list, list):
                for doc_id in gt_list:
                    if isinstance(doc_id, list):
                        referenced_ids.update(doc_id)
                    else:
                        referenced_ids.add(doc_id)

        sample_corpus = self.corpus_data[
            self.corpus_data["doc_id"].isin(referenced_ids)
        ]

        logger.info(
            "Validation sample: %d QA rows, %d corpus rows",
            len(sample_qa),
            len(sample_corpus),
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            qa_tmp = Path(tmp_dir) / "qa.parquet"
            corpus_tmp = Path(tmp_dir) / "corpus.parquet"
            sample_qa.to_parquet(qa_tmp)
            sample_corpus.to_parquet(corpus_tmp)

            try:
                from autorag.evaluator import Evaluator

                evaluator = Evaluator(
                    qa_data_path=str(qa_tmp),
                    corpus_data_path=str(corpus_tmp),
                    project_dir=str(Path(tmp_dir) / "project"),
                )
                evaluator.start_trial(yaml_path=yaml_path, skip_validation=True)
                logger.info("Validation passed successfully.")
                return True
            except Exception as e:
                logger.error("Validation failed: %s", e)
                raise RuntimeError(f"Validation failed: {e}") from e

    def _validate_data_schema(self) -> None:
        """Check that QA and corpus DataFrames have required columns."""
        required_qa_cols = {"qid", "query", "retrieval_gt", "generation_gt"}
        required_corpus_cols = {"doc_id", "contents"}

        missing_qa = required_qa_cols - set(self.qa_data.columns)
        if missing_qa:
            raise ValueError(f"QA data missing columns: {missing_qa}")

        missing_corpus = required_corpus_cols - set(self.corpus_data.columns)
        if missing_corpus:
            raise ValueError(f"Corpus data missing columns: {missing_corpus}")
