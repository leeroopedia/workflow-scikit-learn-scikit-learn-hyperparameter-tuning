"""Cross-validation result analysis.

Provides utilities for examining and summarizing the cv_results_ from
a completed hyperparameter search.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def analyze_cv_results(
    search: Any,
    top_n: int = 10,
) -> pd.DataFrame:
    """Convert cv_results_ to a sorted DataFrame and display top candidates.

    Args:
        search: Fitted GridSearchCV or RandomizedSearchCV object.
        top_n: Number of top results to display.

    Returns:
        DataFrame of cv_results_ sorted by rank.
    """
    results_df = pd.DataFrame(search.cv_results_)

    # Select key columns for display
    display_cols = ["rank_test_score", "mean_test_score", "std_test_score"]
    if "mean_train_score" in results_df.columns:
        display_cols.append("mean_train_score")
    display_cols.append("mean_fit_time")
    display_cols.append("params")

    results_df = results_df.sort_values("rank_test_score")

    logger.info("Top %d hyperparameter configurations:", top_n)
    top = results_df[display_cols].head(top_n)
    for idx, row in top.iterrows():
        train_info = ""
        if "mean_train_score" in row:
            train_info = f", train={row['mean_train_score']:.4f}"
        logger.info(
            "  Rank %d: test=%.4f (+/- %.4f)%s, fit_time=%.2fs | %s",
            row["rank_test_score"],
            row["mean_test_score"],
            row["std_test_score"],
            train_info,
            row["mean_fit_time"],
            row["params"],
        )

    # Check for potential overfitting
    if "mean_train_score" in results_df.columns:
        best = results_df.iloc[0]
        gap = best["mean_train_score"] - best["mean_test_score"]
        if gap > 0.1:
            logger.warning(
                "Potential overfitting detected: train-test gap = %.4f "
                "(train=%.4f, test=%.4f)",
                gap,
                best["mean_train_score"],
                best["mean_test_score"],
            )

    return results_df


def print_best_params(search: Any) -> dict[str, Any]:
    """Log and return the best parameters from a fitted search.

    Args:
        search: Fitted GridSearchCV or RandomizedSearchCV object.

    Returns:
        Dictionary of best parameters.
    """
    logger.info("=" * 60)
    logger.info("BEST CONFIGURATION")
    logger.info("=" * 60)
    logger.info("Best CV score: %.4f", search.best_score_)
    logger.info("Best parameters:")
    for param, value in search.best_params_.items():
        logger.info("  %s: %s", param, value)
    logger.info("=" * 60)

    # Score variance across folds for the best candidate
    best_idx = search.best_index_
    cv_results = search.cv_results_
    n_splits = sum(1 for k in cv_results if k.startswith("split") and k.endswith("_test_score"))
    fold_scores = [cv_results[f"split{i}_test_score"][best_idx] for i in range(n_splits)]
    logger.info(
        "Best model fold scores: %s",
        ", ".join(f"{s:.4f}" for s in fold_scores),
    )
    logger.info(
        "Score std across folds: %.4f",
        np.std(fold_scores),
    )

    return search.best_params_
