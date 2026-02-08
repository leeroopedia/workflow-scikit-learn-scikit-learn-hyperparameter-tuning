"""Pipeline construction utilities.

Builds scikit-learn pipelines with configurable preprocessing
and classifier steps.
"""

import logging
from typing import Any

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import SVC

logger = logging.getLogger(__name__)

SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    "none": None,
}

CLASSIFIERS = {
    "logistic_regression": LogisticRegression,
    "svm": SVC,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
}

# Default kwargs per classifier to ensure reasonable starting behavior
CLASSIFIER_DEFAULTS: dict[str, dict[str, Any]] = {
    "logistic_regression": {"max_iter": 200, "random_state": 42},
    "svm": {"random_state": 42},
    "random_forest": {"random_state": 42, "n_jobs": -1},
    "gradient_boosting": {"random_state": 42},
}


def build_pipeline(config: dict[str, Any]) -> Pipeline:
    """Build a scikit-learn Pipeline from configuration.

    Constructs a pipeline with an optional scaler step and a classifier step.
    The pipeline uses named steps so that hyperparameters can be addressed
    with double-underscore notation (e.g., ``classifier__C``).

    Args:
        config: Pipeline configuration dict with keys 'scaler' and 'classifier'.

    Returns:
        An unfitted scikit-learn Pipeline.

    Raises:
        ValueError: If the scaler or classifier name is not recognized.
    """
    pipeline_cfg = config.get("pipeline", {})
    scaler_name = pipeline_cfg.get("scaler", "standard")
    classifier_name = pipeline_cfg.get("classifier", "svm")

    if scaler_name not in SCALERS:
        raise ValueError(
            f"Unknown scaler '{scaler_name}'. Choose from: {list(SCALERS.keys())}"
        )
    if classifier_name not in CLASSIFIERS:
        raise ValueError(
            f"Unknown classifier '{classifier_name}'. "
            f"Choose from: {list(CLASSIFIERS.keys())}"
        )

    steps = []

    # Add scaler step
    if scaler_name != "none":
        scaler_cls = SCALERS[scaler_name]
        steps.append(("scaler", scaler_cls()))
        logger.info("Pipeline scaler: %s", scaler_name)

    # Add classifier step
    clf_cls = CLASSIFIERS[classifier_name]
    clf_kwargs = CLASSIFIER_DEFAULTS.get(classifier_name, {})
    steps.append(("classifier", clf_cls(**clf_kwargs)))
    logger.info("Pipeline classifier: %s", classifier_name)

    pipeline = Pipeline(steps)
    logger.info("Built pipeline with %d steps: %s", len(steps), pipeline)
    return pipeline
