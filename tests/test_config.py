"""Tests for configuration loading and parameter utilities."""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_yaml_config
from src.utils.param_utils import make_combinations


class TestLoadYamlConfig:
    """Tests for YAML configuration loading."""

    def test_load_simple_config(self, tmp_path: Path) -> None:
        config = {
            "node_lines": [
                {
                    "node_line_name": "test_line",
                    "nodes": [{"node_type": "generator", "modules": []}],
                }
            ]
        }
        yaml_path = tmp_path / "config.yaml"
        with open(yaml_path, "w") as f:
            yaml.dump(config, f)

        result = load_yaml_config(str(yaml_path))
        assert "node_lines" in result
        assert result["node_lines"][0]["node_line_name"] == "test_line"

    def test_env_variable_substitution(self, tmp_path: Path) -> None:
        os.environ["TEST_PROJECT_DIR"] = "/tmp/test_project"
        config_text = "path: ${TEST_PROJECT_DIR}/resources\n"
        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text(config_text)

        result = load_yaml_config(str(yaml_path))
        assert result["path"] == "/tmp/test_project/resources"
        del os.environ["TEST_PROJECT_DIR"]

    def test_tuple_conversion(self, tmp_path: Path) -> None:
        config_text = "weight_range: '(4,80)'\n"
        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text(config_text)

        result = load_yaml_config(str(yaml_path))
        assert result["weight_range"] == (4, 80)

    def test_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_yaml_config("/nonexistent/config.yaml")


class TestMakeCombinations:
    """Tests for parameter combination expansion."""

    def test_single_list(self) -> None:
        result = make_combinations({"a": [1, 2, 3]})
        assert len(result) == 3
        assert result[0] == {"a": 1}

    def test_multiple_lists(self) -> None:
        result = make_combinations({"a": [1, 2], "b": [10, 20]})
        assert len(result) == 4

    def test_mixed_scalar_and_list(self) -> None:
        result = make_combinations({"a": [1, 2], "b": "fixed"})
        assert len(result) == 2
        assert all(r["b"] == "fixed" for r in result)

    def test_empty_dict(self) -> None:
        result = make_combinations({})
        assert result == [{}]

    def test_all_scalars(self) -> None:
        result = make_combinations({"a": 1, "b": "x"})
        assert len(result) == 1
        assert result[0] == {"a": 1, "b": "x"}
