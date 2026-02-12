"""
Parameter combination utilities.

Generates the Cartesian product of module parameter grids so that every
combination is evaluated during an optimization trial.
"""

import itertools
from typing import Any, Dict, List


def make_combinations(target_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Expand a parameter dictionary with list values into all combinations.

    Each key whose value is a list is treated as a set of candidates.
    The Cartesian product of all such lists is computed, yielding one
    dictionary per combination.  Keys with scalar values are included
    unchanged in every combination.

    Args:
        target_dict: Dictionary where list values represent parameter
            candidates. For example::

                {"model": ["gpt-4o-mini", "gpt-4o"], "temperature": [0.5, 1.0]}

    Returns:
        List of dictionaries, one per parameter combination.

    Example::

        combos = make_combinations({"a": [1, 2], "b": [10]})
        # [{"a": 1, "b": 10}, {"a": 2, "b": 10}]
    """
    if not target_dict:
        return [{}]

    list_keys = []
    list_values = []
    scalar_items: Dict[str, Any] = {}

    for key, value in target_dict.items():
        if isinstance(value, list):
            list_keys.append(key)
            list_values.append(value)
        else:
            scalar_items[key] = value

    if not list_keys:
        return [dict(scalar_items)]

    combinations = []
    for combo in itertools.product(*list_values):
        merged = dict(scalar_items)
        for key, val in zip(list_keys, combo):
            merged[key] = val
        combinations.append(merged)

    return combinations
