"""Parameter space construction for grid and randomized search.

Converts YAML configuration into parameter grids (for GridSearchCV)
or parameter distributions (for RandomizedSearchCV).
"""

import logging
from typing import Any

from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import ParameterGrid

logger = logging.getLogger(__name__)

DISTRIBUTION_MAP = {
    "loguniform": loguniform,
    "uniform": uniform,
    "randint": randint,
}


def build_param_grid(
    config: dict[str, Any], classifier_name: str
) -> dict[str, list] | list[dict[str, list]]:
    """Build a parameter grid for GridSearchCV.

    Looks up the classifier's parameter grid from the config and returns
    it in the format expected by GridSearchCV.

    Args:
        config: Full configuration dict containing 'param_grids'.
        classifier_name: Name of the classifier (e.g., 'svm').

    Returns:
        Parameter grid dict mapping parameter names to value lists.

    Raises:
        KeyError: If no parameter grid is defined for the classifier.
    """
    grids = config.get("param_grids", {})
    if classifier_name not in grids:
        raise KeyError(
            f"No parameter grid defined for '{classifier_name}'. "
            f"Available grids: {list(grids.keys())}"
        )

    param_grid = grids[classifier_name]
    n_combinations = len(ParameterGrid(param_grid))
    logger.info(
        "Parameter grid for '%s': %d parameters, %d combinations",
        classifier_name,
        len(param_grid),
        n_combinations,
    )
    for name, values in param_grid.items():
        logger.debug("  %s: %s", name, values)

    return param_grid


def _resolve_distribution(spec: dict[str, Any]) -> Any:
    """Convert a YAML distribution spec into a scipy.stats distribution.

    Args:
        spec: Dict with 'distribution', 'low', 'high' keys.

    Returns:
        A scipy.stats distribution object with a .rvs() method.
    """
    dist_name = spec["distribution"]
    low = spec["low"]
    high = spec["high"]

    if dist_name not in DISTRIBUTION_MAP:
        raise ValueError(
            f"Unknown distribution '{dist_name}'. "
            f"Available: {list(DISTRIBUTION_MAP.keys())}"
        )

    dist_cls = DISTRIBUTION_MAP[dist_name]

    if dist_name == "uniform":
        # scipy.stats.uniform(loc, scale) generates [loc, loc+scale]
        return dist_cls(loc=low, scale=high - low)
    elif dist_name == "randint":
        # scipy.stats.randint(low, high) generates [low, high)
        return dist_cls(low, high)
    else:
        # loguniform(a, b) generates from [a, b]
        return dist_cls(low, high)


def build_param_distributions(
    config: dict[str, Any], classifier_name: str
) -> dict[str, Any]:
    """Build parameter distributions for RandomizedSearchCV.

    Converts YAML distribution specs into scipy.stats distribution objects
    that RandomizedSearchCV can sample from.

    Args:
        config: Full configuration dict containing 'param_distributions'.
        classifier_name: Name of the classifier (e.g., 'svm').

    Returns:
        Dict mapping parameter names to distributions or value lists.

    Raises:
        KeyError: If no distributions are defined for the classifier.
    """
    all_dists = config.get("param_distributions", {})
    if classifier_name not in all_dists:
        raise KeyError(
            f"No parameter distributions defined for '{classifier_name}'. "
            f"Available: {list(all_dists.keys())}"
        )

    raw_dists = all_dists[classifier_name]
    resolved: dict[str, Any] = {}

    for param_name, spec in raw_dists.items():
        if isinstance(spec, dict) and "distribution" in spec:
            resolved[param_name] = _resolve_distribution(spec)
            logger.debug(
                "  %s: %s(%s, %s)",
                param_name,
                spec["distribution"],
                spec["low"],
                spec["high"],
            )
        else:
            # Plain list of values
            resolved[param_name] = spec
            logger.debug("  %s: %s", param_name, spec)

    logger.info(
        "Parameter distributions for '%s': %d parameters",
        classifier_name,
        len(resolved),
    )
    return resolved
