"""
Module schema for individual RAG module configurations.

A Module represents a single candidate implementation for a node
(e.g., ``bm25`` for lexical retrieval, ``vectordb`` for semantic
retrieval). Each module carries its own parameter grid.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from src.utils.param_utils import make_combinations


@dataclass
class Module:
    """A single module candidate within a node.

    Attributes:
        module_type: The registered name of the module (e.g., ``"bm25"``).
        module_param: Dictionary of parameters, where list values expand
            into a combinatorial grid.
        module: Optional resolved callable for the module implementation.
    """

    module_type: str
    module_param: Dict[str, Any] = field(default_factory=dict)
    module: Optional[Callable] = field(default=None, repr=False)

    @classmethod
    def from_dict(cls, module_dict: Dict[str, Any]) -> "Module":
        """Create a Module from a YAML-derived dictionary.

        Args:
            module_dict: Dictionary with ``module_type`` and optional
                parameter keys.

        Returns:
            A new Module instance.
        """
        module_type = module_dict["module_type"]
        params = {k: v for k, v in module_dict.items() if k != "module_type"}
        return cls(module_type=module_type, module_param=params)

    def get_param_combinations(self) -> List[Dict[str, Any]]:
        """Generate all parameter combinations for this module.

        Returns:
            List of parameter dictionaries, one per combination.
        """
        return make_combinations(self.module_param)
