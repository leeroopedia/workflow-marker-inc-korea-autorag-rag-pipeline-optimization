"""Tests for Node and Module schema parsing."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.schemas.module import Module
from src.schemas.node import Node


class TestModule:
    """Tests for Module schema."""

    def test_from_dict(self) -> None:
        d = {
            "module_type": "bm25",
            "bm25_tokenizer": ["porter_stemmer", "space"],
        }
        mod = Module.from_dict(d)
        assert mod.module_type == "bm25"
        assert mod.module_param == {"bm25_tokenizer": ["porter_stemmer", "space"]}

    def test_get_param_combinations(self) -> None:
        mod = Module(
            module_type="llama_index_llm",
            module_param={"model": ["gpt-4o-mini", "gpt-4o"], "temperature": [0.5, 1.0]},
        )
        combos = mod.get_param_combinations()
        assert len(combos) == 4


class TestNode:
    """Tests for Node schema."""

    def test_from_dict(self) -> None:
        d = {
            "node_type": "lexical_retrieval",
            "strategy": {"metrics": ["retrieval_f1"]},
            "top_k": 10,
            "modules": [
                {"module_type": "bm25", "bm25_tokenizer": ["porter_stemmer"]}
            ],
        }
        node = Node.from_dict(d)
        assert node.node_type == "lexical_retrieval"
        assert node.node_params == {"top_k": 10}
        assert len(node.modules) == 1

    def test_get_all_module_combinations(self) -> None:
        d = {
            "node_type": "generator",
            "strategy": {"metrics": ["bleu"]},
            "modules": [
                {"module_type": "llama_index_llm", "model": ["a", "b"], "temperature": [0.5, 1.0]},
            ],
        }
        node = Node.from_dict(d)
        combos = node.get_all_module_combinations()
        assert len(combos) == 4
        assert all("module_type" in c for c in combos)
