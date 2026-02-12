"""
Module selection strategies.

After all module candidates in a node have been evaluated, a strategy
function selects the best-performing module based on aggregate metric
scores.  Three strategies are provided: mean, reciprocal rank, and
normalized mean.
"""

import logging
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def select_best(
    results: List[pd.DataFrame],
    columns: Iterable[str],
    metadatas: Optional[List[Any]] = None,
    strategy_name: str = "mean",
) -> Tuple[pd.DataFrame, Any]:
    """Select the best module result using the specified strategy.

    Args:
        results: List of DataFrames, one per module evaluation run.
            Each DataFrame must contain the specified metric columns.
        columns: Metric column names to consider for selection.
        metadatas: Optional list of metadata objects (one per result),
            such as module parameters.  The winning metadata is returned.
        strategy_name: Selection strategy. One of ``"mean"``,
            ``"reciprocal_rank"``, or ``"normalized_mean"``.

    Returns:
        Tuple of ``(best_result_df, best_metadata)``.

    Raises:
        ValueError: If ``strategy_name`` is not recognized or if
            ``results`` is empty.
    """
    if not results:
        raise ValueError("Cannot select best from empty results list.")

    columns = list(columns)
    if metadatas is None:
        metadatas = [None] * len(results)

    strategies = {
        "mean": _select_best_average,
        "reciprocal_rank": _select_best_rr,
        "normalized_mean": _select_normalize_mean,
    }

    strategy_fn = strategies.get(strategy_name)
    if strategy_fn is None:
        raise ValueError(
            f"Unknown strategy '{strategy_name}'. "
            f"Choose from: {list(strategies.keys())}"
        )

    return strategy_fn(results, columns, metadatas)


def _select_best_average(
    results: List[pd.DataFrame],
    columns: List[str],
    metadatas: List[Any],
) -> Tuple[pd.DataFrame, Any]:
    """Select the module with the highest mean across metrics.

    Computes the mean of each metric column for every module result,
    then picks the module with the highest average of those means.
    """
    scores = []
    for df in results:
        means = [df[col].mean() for col in columns if col in df.columns]
        scores.append(np.mean(means) if means else 0.0)

    best_idx = int(np.argmax(scores))
    logger.info(
        "Average strategy selected module %d with score %.4f",
        best_idx,
        scores[best_idx],
    )
    return results[best_idx], metadatas[best_idx]


def _select_best_rr(
    results: List[pd.DataFrame],
    columns: List[str],
    metadatas: List[Any],
) -> Tuple[pd.DataFrame, Any]:
    """Select using Reciprocal Rank aggregation.

    For each metric column, modules are ranked.  The reciprocal of each
    rank is summed across metrics.  The module with the highest total
    reciprocal rank wins.
    """
    n = len(results)
    rr_scores = np.zeros(n)

    for col in columns:
        means = []
        for df in results:
            if col in df.columns:
                means.append(df[col].mean())
            else:
                means.append(0.0)

        # Rank in descending order (best = rank 1)
        order = np.argsort(means)[::-1]
        for rank, idx in enumerate(order, start=1):
            rr_scores[idx] += 1.0 / rank

    best_idx = int(np.argmax(rr_scores))
    logger.info(
        "Reciprocal rank strategy selected module %d with score %.4f",
        best_idx,
        rr_scores[best_idx],
    )
    return results[best_idx], metadatas[best_idx]


def _select_normalize_mean(
    results: List[pd.DataFrame],
    columns: List[str],
    metadatas: List[Any],
) -> Tuple[pd.DataFrame, Any]:
    """Select using normalized mean aggregation.

    Each metric column is min-max normalized to [0, 1] across all
    modules, then the mean of normalized scores determines the winner.
    """
    n = len(results)
    all_means = np.zeros((n, len(columns)))

    for j, col in enumerate(columns):
        for i, df in enumerate(results):
            if col in df.columns:
                all_means[i, j] = df[col].mean()

    # Normalize each column to [0, 1]
    for j in range(len(columns)):
        col_min = all_means[:, j].min()
        col_max = all_means[:, j].max()
        if col_max > col_min:
            all_means[:, j] = (all_means[:, j] - col_min) / (col_max - col_min)
        else:
            all_means[:, j] = 1.0

    scores = all_means.mean(axis=1)
    best_idx = int(np.argmax(scores))
    logger.info(
        "Normalized mean strategy selected module %d with score %.4f",
        best_idx,
        scores[best_idx],
    )
    return results[best_idx], metadatas[best_idx]
