"""
Configuration loading and environment variable substitution.

Handles YAML config parsing for RAG pipeline definitions, including
environment variable expansion and string-to-tuple conversion for
parameter ranges.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, Union

import yaml


def load_yaml_config(yaml_path: Union[str, Path]) -> Dict[str, Any]:
    """Load and parse a YAML pipeline configuration file.

    Reads the YAML file, substitutes environment variables (``${VAR}``
    syntax), and converts string tuple representations like ``"(4,80)"``
    into actual Python tuples for parameter range specifications.

    Args:
        yaml_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary with ``node_lines`` and optional
        ``vectordb`` keys.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        yaml.YAMLError: If the YAML file is malformed.

    Example::

        config = load_yaml_config("config/simple_openai.yaml")
        print(config["node_lines"][0]["node_line_name"])
    """
    yaml_path = Path(yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Config file not found: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config = _convert_env_in_dict(config)
    config = _convert_string_to_tuple_in_dict(config)
    return config


def _convert_env_in_dict(data: Any) -> Any:
    """Recursively replace ``${VAR}`` with environment variable values."""
    if isinstance(data, dict):
        return {k: _convert_env_in_dict(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_convert_env_in_dict(item) for item in data]
    if isinstance(data, str):
        pattern = re.compile(r"\$\{(\w+)\}")
        match = pattern.search(data)
        if match:
            env_var = match.group(1)
            env_value = os.environ.get(env_var, "")
            return pattern.sub(env_value, data)
    return data


def _convert_string_to_tuple_in_dict(data: Any) -> Any:
    """Recursively convert string tuples like ``"(4,80)"`` to real tuples."""
    if isinstance(data, dict):
        return {k: _convert_string_to_tuple_in_dict(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_convert_string_to_tuple_in_dict(item) for item in data]
    if isinstance(data, str):
        tuple_pattern = re.compile(r"^\(([^)]+)\)$")
        match = tuple_pattern.match(data.strip())
        if match:
            elements = match.group(1).split(",")
            try:
                return tuple(
                    float(e.strip()) if "." in e else int(e.strip())
                    for e in elements
                )
            except ValueError:
                return data
    return data
