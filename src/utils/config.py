"""Configuration loading and validation.

Reads YAML configuration files and provides default values for
missing settings.
"""

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: dict[str, Any] = {
    "data": {
        "dataset": "breast_cancer",
        "test_size": 0.2,
        "random_state": 42,
        "synthetic": {
            "n_samples": 1000,
            "n_features": 20,
            "n_informative": 10,
            "n_classes": 2,
        },
    },
    "pipeline": {
        "scaler": "standard",
        "classifier": "svm",
    },
    "search": {
        "strategy": "grid",
        "scoring": "accuracy",
        "cv_folds": 5,
        "n_jobs": -1,
        "verbose": 1,
        "refit": True,
        "return_train_score": True,
        "random": {
            "n_iter": 50,
            "random_state": 42,
        },
    },
    "param_grids": {
        "svm": {
            "classifier__C": [0.1, 1.0, 10.0, 100.0],
            "classifier__kernel": ["linear", "rbf", "poly"],
            "classifier__gamma": ["scale", "auto"],
        },
    },
    "param_distributions": {},
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override dict into base dict."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load configuration from a YAML file, merged with defaults.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Merged configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r") as f:
        user_config = yaml.safe_load(f) or {}

    config = _deep_merge(DEFAULT_CONFIG, user_config)
    logger.info("Loaded configuration from %s", config_path)
    return config
