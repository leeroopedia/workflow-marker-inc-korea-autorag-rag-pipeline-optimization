"""
Module and node registry for dynamic lookup.

Maps node type names and module type names to their AutoRAG implementation
paths, enabling the plugin architecture where new modules can be added
without changing orchestration code.
"""

import importlib
import logging
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

# Node type → (module_path, function_name)
NODE_REGISTRY: Dict[str, Dict[str, str]] = {
    "query_expansion": {
        "module": "autorag.nodes.queryexpansion.run",
        "function": "run_query_expansion_node",
    },
    "lexical_retrieval": {
        "module": "autorag.nodes.lexicalretrieval.run",
        "function": "run_retrieval_node",
    },
    "semantic_retrieval": {
        "module": "autorag.nodes.semanticretrieval.run",
        "function": "run_retrieval_node",
    },
    "hybrid_retrieval": {
        "module": "autorag.nodes.hybridretrieval.run",
        "function": "run_retrieval_node",
    },
    "passage_reranker": {
        "module": "autorag.nodes.passagereranker.run",
        "function": "run_passage_reranker_node",
    },
    "passage_filter": {
        "module": "autorag.nodes.passagefilter.run",
        "function": "run_passage_filter_node",
    },
    "passage_compressor": {
        "module": "autorag.nodes.passagecompressor.run",
        "function": "run_passage_compressor_node",
    },
    "passage_augmenter": {
        "module": "autorag.nodes.passageaugmenter.run",
        "function": "run_passage_augmenter_node",
    },
    "prompt_maker": {
        "module": "autorag.nodes.promptmaker.run",
        "function": "run_prompt_maker_node",
    },
    "generator": {
        "module": "autorag.nodes.generator.run",
        "function": "run_generator_node",
    },
}

# Module type → (module_path, class_name)
MODULE_REGISTRY: Dict[str, Dict[str, str]] = {
    "bm25": {
        "module": "autorag.nodes.lexicalretrieval.bm25",
        "class": "BM25",
    },
    "vectordb": {
        "module": "autorag.nodes.semanticretrieval.vectordb",
        "class": "VectorDB",
    },
    "hybrid_rrf": {
        "module": "autorag.nodes.hybridretrieval.hybrid_rrf",
        "class": "HybridRRF",
    },
    "hybrid_cc": {
        "module": "autorag.nodes.hybridretrieval.hybrid_cc",
        "class": "HybridCC",
    },
    "fstring": {
        "module": "autorag.nodes.promptmaker.fstring",
        "class": "Fstring",
    },
    "long_context_reorder": {
        "module": "autorag.nodes.promptmaker.long_context_reorder",
        "class": "LongContextReorder",
    },
    "llama_index_llm": {
        "module": "autorag.nodes.generator.llama_index_llm",
        "class": "LlamaIndexLLM",
    },
}


def get_support_nodes(node_type: str) -> Optional[Callable]:
    """Resolve a node type name to its runner function.

    Args:
        node_type: The node type identifier (e.g., ``"lexical_retrieval"``).

    Returns:
        The runner function for the node, or ``None`` if not found.
    """
    entry = NODE_REGISTRY.get(node_type)
    if entry is None:
        logger.warning("Unknown node type: %s", node_type)
        return None
    return _dynamic_import(entry["module"], entry["function"])


def get_support_modules(module_type: str) -> Optional[Any]:
    """Resolve a module type name to its implementation class.

    Args:
        module_type: The module type identifier (e.g., ``"bm25"``).

    Returns:
        The module class, or ``None`` if not found.
    """
    entry = MODULE_REGISTRY.get(module_type)
    if entry is None:
        logger.warning("Unknown module type: %s", module_type)
        return None
    return _dynamic_import(entry["module"], entry["class"])


def _dynamic_import(module_path: str, attr_name: str) -> Any:
    """Dynamically import an attribute from a module.

    Args:
        module_path: Dotted module path (e.g., ``"autorag.nodes.generator.run"``).
        attr_name: Name of the attribute to retrieve.

    Returns:
        The imported attribute (function or class).

    Raises:
        ImportError: If the module cannot be imported.
        AttributeError: If the attribute does not exist.
    """
    mod = importlib.import_module(module_path)
    return getattr(mod, attr_name)
