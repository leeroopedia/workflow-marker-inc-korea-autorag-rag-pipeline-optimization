"""
Node schema for RAG pipeline nodes.

A Node represents a single processing stage in the RAG pipeline
(e.g., retrieval, reranking, prompt making, generation). Each node
contains one or more candidate Modules whose performance is compared
during optimization.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from src.schemas.module import Module


@dataclass
class Node:
    """A pipeline node that evaluates multiple module candidates.

    Attributes:
        node_type: The type of node (e.g., ``"lexical_retrieval"``).
        strategy: Metric selection strategy configuration with keys
            like ``metrics``, ``speed_threshold``, etc.
        node_params: Parameters applied to all modules in this node
            (e.g., ``top_k``).
        modules: List of candidate Module instances to evaluate.
        run_node: Resolved runner function, set during initialization.
    """

    node_type: str
    strategy: Dict[str, Any] = field(default_factory=dict)
    node_params: Dict[str, Any] = field(default_factory=dict)
    modules: List[Module] = field(default_factory=list)
    run_node: Optional[Callable] = field(default=None, repr=False)

    @classmethod
    def from_dict(cls, node_dict: Dict[str, Any]) -> "Node":
        """Create a Node from a YAML-derived dictionary.

        Args:
            node_dict: Dictionary with ``node_type``, ``strategy``,
                ``modules``, and optional node-level parameters.

        Returns:
            A new Node instance.
        """
        node_type = node_dict["node_type"]
        strategy = node_dict.get("strategy", {})
        modules = [
            Module.from_dict(m) for m in node_dict.get("modules", [])
        ]

        # Everything else is a node-level parameter (e.g., top_k)
        reserved = {"node_type", "strategy", "modules"}
        node_params = {k: v for k, v in node_dict.items() if k not in reserved}

        return cls(
            node_type=node_type,
            strategy=strategy,
            node_params=node_params,
            modules=modules,
        )

    def get_all_module_combinations(self) -> List[Dict[str, Any]]:
        """Get all module + parameter combinations for this node.

        Returns:
            List of dictionaries, each containing ``module_type`` plus
            all parameter keys for one evaluation run.
        """
        all_combos = []
        for module in self.modules:
            for params in module.get_param_combinations():
                combo = {"module_type": module.module_type}
                combo.update(self.node_params)
                combo.update(params)
                all_combos.append(combo)
        return all_combos
