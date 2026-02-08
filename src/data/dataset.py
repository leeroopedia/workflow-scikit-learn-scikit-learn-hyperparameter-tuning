"""Dataset loading and train/test splitting.

Handles loading built-in scikit-learn datasets or generating synthetic data,
then splitting into train and holdout test sets.
"""

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import (
    load_breast_cancer,
    load_digits,
    load_iris,
    load_wine,
    make_classification,
)
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

BUILTIN_DATASETS = {
    "iris": load_iris,
    "digits": load_digits,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer,
}


def load_dataset(
    config: dict[str, Any],
) -> tuple[NDArray[np.floating], NDArray[np.integer]]:
    """Load a dataset based on configuration.

    Args:
        config: Data configuration dict with keys 'dataset' and optionally
            'synthetic' for synthetic dataset parameters.

    Returns:
        Tuple of (X, y) arrays.

    Raises:
        ValueError: If dataset name is not recognized.
    """
    dataset_name = config["dataset"]

    if dataset_name == "synthetic":
        synth = config.get("synthetic", {})
        X, y = make_classification(
            n_samples=synth.get("n_samples", 1000),
            n_features=synth.get("n_features", 20),
            n_informative=synth.get("n_informative", 10),
            n_classes=synth.get("n_classes", 2),
            random_state=config.get("random_state", 42),
        )
        logger.info(
            "Generated synthetic dataset: %d samples, %d features, %d classes",
            X.shape[0],
            X.shape[1],
            synth.get("n_classes", 2),
        )
    elif dataset_name in BUILTIN_DATASETS:
        data = BUILTIN_DATASETS[dataset_name](return_X_y=True)
        X, y = data[0], data[1]
        logger.info(
            "Loaded '%s' dataset: %d samples, %d features",
            dataset_name,
            X.shape[0],
            X.shape[1],
        )
    else:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Choose from: {list(BUILTIN_DATASETS.keys())} or 'synthetic'."
        )

    return X, y


def prepare_data(
    X: NDArray[np.floating],
    y: NDArray[np.integer],
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[
    NDArray[np.floating],
    NDArray[np.floating],
    NDArray[np.integer],
    NDArray[np.integer],
]:
    """Split data into training and holdout test sets.

    Uses stratified splitting to preserve class proportions.

    Args:
        X: Feature matrix of shape (n_samples, n_features).
        y: Target array of shape (n_samples,).
        test_size: Fraction of data reserved for holdout testing.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(
        "Split data: %d train samples, %d test samples (test_size=%.2f)",
        X_train.shape[0],
        X_test.shape[0],
        test_size,
    )
    return X_train, X_test, y_train, y_test
