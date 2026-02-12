"""
Node line execution engine.

A node line is a sequential chain of nodes within the RAG pipeline.
The output of each node is fed as input to the next node in the line.
The best-performing module from each node is selected before
propagation.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.schemas.node import Node

logger = logging.getLogger(__name__)


def run_node_line(
    nodes: List[Node],
    node_line_dir: str,
    previous_result: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Execute a sequence of nodes, chaining each best result forward.

    For each node in the line, all configured module candidates are
    evaluated against the input data.  The best module (selected by
    the node's strategy) produces the output that feeds the next node.

    Args:
        nodes: Ordered list of Node objects to execute.
        node_line_dir: Directory to save per-node results and summaries.
        previous_result: Output DataFrame from the prior node line, or
            the initial QA data for the first line.

    Returns:
        DataFrame containing the best module's output from the final
        node in the line.

    Raises:
        ValueError: If ``previous_result`` is ``None`` and no QA data
            is found in the project directory.
    """
    node_line_path = Path(node_line_dir)
    node_line_path.mkdir(parents=True, exist_ok=True)

    current_result = previous_result
    summary_rows: List[Dict[str, Any]] = []

    for node in nodes:
        node_dir = node_line_path / node.node_type
        node_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Running node: %s", node.node_type)
        combinations = node.get_all_module_combinations()
        logger.info(
            "  %d module combinations to evaluate", len(combinations)
        )

        if node.run_node is not None:
            # Delegate to the AutoRAG node runner
            current_result = node.run_node(
                modules=combinations,
                previous_result=current_result,
                node_dir=str(node_dir),
                strategy=node.strategy,
            )
        else:
            logger.warning(
                "  No runner assigned for node %s; passing through",
                node.node_type,
            )

        summary_rows.append({
            "node_type": node.node_type,
            "num_combinations": len(combinations),
            "best_module": _get_best_module_name(node_dir),
        })

    # Write node line summary
    summary_df = pd.DataFrame(summary_rows)
    summary_path = node_line_path / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("Node line summary saved to %s", summary_path)

    return current_result


def _get_best_module_name(node_dir: Path) -> str:
    """Read the best module name from a node's summary file."""
    summary_path = node_dir / "summary.csv"
    if summary_path.exists():
        try:
            df = pd.read_csv(summary_path)
            if "module_name" in df.columns and len(df) > 0:
                return str(df.iloc[0]["module_name"])
        except Exception:
            pass
    return "unknown"


def make_node_lines(
    node_line_dicts: List[Dict[str, Any]],
) -> Dict[str, List[Node]]:
    """Parse YAML node line definitions into Node objects.

    Args:
        node_line_dicts: List of node line dictionaries from the YAML
            config's ``node_lines`` key.

    Returns:
        Dictionary mapping node line names to lists of Node objects.
    """
    node_lines = {}
    for nl_dict in node_line_dicts:
        name = nl_dict["node_line_name"]
        nodes = [Node.from_dict(n) for n in nl_dict.get("nodes", [])]
        node_lines[name] = nodes
    return node_lines
