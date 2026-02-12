"""Evaluation orchestration: trial execution and metric-based module selection."""

from src.evaluation.evaluator import PipelineEvaluator
from src.evaluation.strategy import select_best

__all__ = ["PipelineEvaluator", "select_best"]
