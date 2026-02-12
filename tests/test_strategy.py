"""Tests for module selection strategies."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.strategy import select_best


def _make_results():
    """Create sample evaluation results for testing."""
    df1 = pd.DataFrame({"metric_a": [0.8, 0.7], "metric_b": [0.6, 0.5]})
    df2 = pd.DataFrame({"metric_a": [0.9, 0.85], "metric_b": [0.7, 0.65]})
    df3 = pd.DataFrame({"metric_a": [0.5, 0.4], "metric_b": [0.9, 0.95]})
    return [df1, df2, df3], ["module_a", "module_b", "module_c"]


class TestSelectBest:
    """Tests for the select_best dispatcher."""

    def test_mean_strategy(self) -> None:
        results, metas = _make_results()
        best_df, best_meta = select_best(
            results, ["metric_a", "metric_b"], metas, "mean"
        )
        assert best_meta == "module_b"

    def test_reciprocal_rank_strategy(self) -> None:
        results, metas = _make_results()
        best_df, best_meta = select_best(
            results, ["metric_a", "metric_b"], metas, "reciprocal_rank"
        )
        assert best_meta == "module_b"

    def test_normalized_mean_strategy(self) -> None:
        results, metas = _make_results()
        best_df, best_meta = select_best(
            results, ["metric_a", "metric_b"], metas, "normalized_mean"
        )
        assert best_meta in ("module_b", "module_c")

    def test_unknown_strategy_raises(self) -> None:
        results, metas = _make_results()
        with pytest.raises(ValueError, match="Unknown strategy"):
            select_best(results, ["metric_a"], metas, "nonexistent")

    def test_empty_results_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            select_best([], ["metric_a"])
