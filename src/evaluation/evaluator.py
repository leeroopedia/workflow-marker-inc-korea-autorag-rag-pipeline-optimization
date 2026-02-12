"""
Pipeline evaluator: the main orchestrator for RAG optimization trials.

The ``PipelineEvaluator`` loads QA and corpus datasets, ingests data
into retrieval indexes, runs all module combinations defined in the
YAML config, and produces a summary identifying the best module per
node.
"""

import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

from src.evaluation.validator import Validator
from src.ingestion.bm25 import ingest_bm25
from src.ingestion.vectordb import ingest_vectordb
from src.nodes.node_line import make_node_lines, run_node_line
from src.schemas.node import Node
from src.utils.config import load_yaml_config

logger = logging.getLogger(__name__)


class PipelineEvaluator:
    """Orchestrates a full RAG pipeline optimization trial.

    Loads evaluation data, builds retrieval indexes, evaluates all
    module combinations defined in the YAML configuration, and
    produces a summary of the best-performing modules.

    Args:
        qa_data_path: Path to QA evaluation parquet file.
        corpus_data_path: Path to corpus parquet file.
        project_dir: Output directory for trial results. Defaults to
            ``"./project_dir"``.

    Attributes:
        qa_data: Loaded QA evaluation DataFrame.
        corpus_data: Loaded corpus DataFrame.
        project_dir: Resolved project directory path.
    """

    def __init__(
        self,
        qa_data_path: str,
        corpus_data_path: str,
        project_dir: Optional[str] = None,
    ) -> None:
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

        self.project_dir = Path(project_dir or "./project_dir")
        self.project_dir.mkdir(parents=True, exist_ok=True)

        # Copy data to project directory
        data_dir = self.project_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        self.qa_data.to_parquet(data_dir / "qa.parquet")
        self.corpus_data.to_parquet(data_dir / "corpus.parquet")

        logger.info(
            "PipelineEvaluator initialized: %d QA rows, %d corpus rows, project=%s",
            len(self.qa_data),
            len(self.corpus_data),
            self.project_dir,
        )

    def start_trial(
        self,
        yaml_path: str,
        skip_validation: bool = False,
        full_ingest: bool = True,
    ) -> Path:
        """Execute a full optimization trial.

        Args:
            yaml_path: Path to the pipeline YAML configuration.
            skip_validation: If ``True``, skip the pre-trial validation
                step.
            full_ingest: If ``True``, build BM25 and vector DB indexes.
                Set to ``False`` if indexes already exist.

        Returns:
            Path to the trial directory containing all results.
        """
        # Validation
        if not skip_validation:
            logger.info("Running pre-trial validation...")
            validator = Validator(
                str(self.qa_data_path), str(self.corpus_data_path)
            )
            validator.validate(yaml_path)

        # Load config
        config = load_yaml_config(yaml_path)
        os.environ["PROJECT_DIR"] = str(self.project_dir)

        # Create trial directory
        trial_dir = self._create_trial_dir()
        config_copy_path = trial_dir / "config.yaml"
        with open(config_copy_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False)

        # Ingest data
        resources_dir = str(self.project_dir / "resources")
        if full_ingest:
            self._ingest_data(config, resources_dir)

        # Parse node lines
        node_line_defs = config.get("node_lines", [])
        node_lines = make_node_lines(node_line_defs)

        # Execute node lines sequentially
        previous_result = self.qa_data
        trial_summary_rows: List[Dict[str, Any]] = []

        for nl_name, nodes in node_lines.items():
            logger.info("Executing node line: %s", nl_name)
            nl_dir = str(trial_dir / nl_name)

            # Resolve node runners from AutoRAG's registry
            self._resolve_node_runners(nodes)

            previous_result = run_node_line(
                nodes=nodes,
                node_line_dir=nl_dir,
                previous_result=previous_result,
            )

            trial_summary_rows.append({
                "node_line_name": nl_name,
                "num_nodes": len(nodes),
            })

        # Write trial summary
        summary_df = pd.DataFrame(trial_summary_rows)
        summary_path = trial_dir / "summary.csv"
        summary_df.to_csv(summary_path, index=False)

        # Write trial metadata
        trial_meta = {
            "trial_name": trial_dir.name,
            "start_time": datetime.now().isoformat(),
            "config_path": str(yaml_path),
            "qa_rows": len(self.qa_data),
            "corpus_rows": len(self.corpus_data),
        }
        with open(trial_dir / "trial.json", "w") as f:
            json.dump(trial_meta, f, indent=2)

        logger.info("Trial complete. Results saved to %s", trial_dir)
        return trial_dir

    def _create_trial_dir(self) -> Path:
        """Create a new numbered trial directory."""
        trial_num = 0
        while (self.project_dir / str(trial_num)).exists():
            trial_num += 1
        trial_dir = self.project_dir / str(trial_num)
        trial_dir.mkdir(parents=True, exist_ok=True)
        return trial_dir

    def _ingest_data(
        self, config: Dict[str, Any], resources_dir: str
    ) -> None:
        """Build BM25 and vector DB indexes from corpus data."""
        logger.info("Ingesting corpus data into retrieval indexes...")

        # BM25 ingestion
        bm25_tokenizers = self._extract_bm25_tokenizers(config)
        for tokenizer in bm25_tokenizers:
            ingest_bm25(
                corpus_data=self.corpus_data,
                resources_dir=resources_dir,
                bm25_tokenizer=tokenizer,
            )

        # Vector DB ingestion
        vectordb_configs = config.get("vectordb", [])
        if vectordb_configs:
            for vdb_config in vectordb_configs:
                resolved_config = dict(vdb_config)
                if "path" not in resolved_config:
                    resolved_config["path"] = str(
                        Path(resources_dir) / resolved_config.get("name", "chroma")
                    )
                ingest_vectordb(
                    corpus_data=self.corpus_data,
                    resources_dir=resources_dir,
                    vectordb_config=resolved_config,
                )
        else:
            ingest_vectordb(
                corpus_data=self.corpus_data,
                resources_dir=resources_dir,
            )

    def _extract_bm25_tokenizers(
        self, config: Dict[str, Any]
    ) -> List[str]:
        """Extract all BM25 tokenizer options from the config."""
        tokenizers = set()
        for nl in config.get("node_lines", []):
            for node in nl.get("nodes", []):
                for module in node.get("modules", []):
                    if module.get("module_type") == "bm25":
                        tok = module.get("bm25_tokenizer", "porter_stemmer")
                        if isinstance(tok, list):
                            tokenizers.update(tok)
                        else:
                            tokenizers.add(tok)
                # Also check strategy retrieval_modules
                for rm in node.get("strategy", {}).get("retrieval_modules", []):
                    if rm.get("module_type") == "bm25":
                        tok = rm.get("bm25_tokenizer", "porter_stemmer")
                        if isinstance(tok, list):
                            tokenizers.update(tok)
                        else:
                            tokenizers.add(tok)
        return list(tokenizers) if tokenizers else ["porter_stemmer"]

    def _resolve_node_runners(self, nodes: List[Node]) -> None:
        """Assign AutoRAG runner functions to nodes."""
        try:
            from autorag.support import get_support_nodes as autorag_get_nodes

            for node in nodes:
                runner = autorag_get_nodes(node.node_type)
                if runner is not None:
                    node.run_node = runner
        except ImportError:
            logger.warning(
                "AutoRAG not installed; node runners will not be resolved. "
                "Install with: pip install autorag"
            )
