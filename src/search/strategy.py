"""Search strategy configuration and execution.

Creates and runs GridSearchCV or RandomizedSearchCV based on configuration.
"""

import logging
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

logger = logging.getLogger(__name__)


def create_search(
    pipeline: Any,
    param_space: dict[str, Any],
    config: dict[str, Any],
) -> GridSearchCV | RandomizedSearchCV:
    """Create a hyperparameter search object.

    Args:
        pipeline: The scikit-learn Pipeline or estimator to tune.
        param_space: Parameter grid (for grid search) or parameter
            distributions (for randomized search).
        config: Search configuration dict with keys like 'strategy',
            'scoring', 'cv_folds', 'n_jobs', etc.

    Returns:
        Configured GridSearchCV or RandomizedSearchCV instance.

    Raises:
        ValueError: If the search strategy is not recognized.
    """
    search_cfg = config.get("search", {})
    strategy = search_cfg.get("strategy", "grid")
    scoring = search_cfg.get("scoring", "accuracy")
    cv_folds = search_cfg.get("cv_folds", 5)
    n_jobs = search_cfg.get("n_jobs", -1)
    verbose = search_cfg.get("verbose", 1)
    refit = search_cfg.get("refit", True)
    return_train_score = search_cfg.get("return_train_score", True)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    if strategy == "grid":
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_space,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            verbose=verbose,
            refit=refit,
            return_train_score=return_train_score,
        )
        logger.info(
            "Created GridSearchCV: scoring=%s, cv=%d folds, n_jobs=%d",
            scoring,
            cv_folds,
            n_jobs,
        )
    elif strategy == "random":
        random_cfg = search_cfg.get("random", {})
        n_iter = random_cfg.get("n_iter", 50)
        random_state = random_cfg.get("random_state", 42)

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_space,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            verbose=verbose,
            refit=refit,
            return_train_score=return_train_score,
            random_state=random_state,
        )
        logger.info(
            "Created RandomizedSearchCV: n_iter=%d, scoring=%s, cv=%d folds",
            n_iter,
            scoring,
            cv_folds,
        )
    else:
        raise ValueError(
            f"Unknown search strategy '{strategy}'. Choose 'grid' or 'random'."
        )

    return search


def run_search(
    search: GridSearchCV | RandomizedSearchCV,
    X_train: NDArray[np.floating],
    y_train: NDArray[np.integer],
) -> GridSearchCV | RandomizedSearchCV:
    """Execute the hyperparameter search.

    Fits the search object on the training data and logs timing information.

    Args:
        search: Configured GridSearchCV or RandomizedSearchCV.
        X_train: Training feature matrix.
        y_train: Training target array.

    Returns:
        Fitted search object with cv_results_, best_params_, etc.
    """
    strategy_name = type(search).__name__
    logger.info("Starting %s...", strategy_name)

    start_time = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - start_time

    logger.info(
        "%s completed: %.2f seconds, %d candidates evaluated",
        strategy_name,
        elapsed,
        len(search.cv_results_["params"]),
    )
    logger.info("Best CV score: %.4f", search.best_score_)
    logger.info("Best parameters: %s", search.best_params_)

    return search
