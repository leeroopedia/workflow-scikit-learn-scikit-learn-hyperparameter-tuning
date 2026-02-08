"""Holdout test set evaluation.

Evaluates the best model from hyperparameter search on the final
holdout test set to estimate generalization performance.
"""

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


def evaluate_on_holdout(
    search: Any,
    X_test: NDArray[np.floating],
    y_test: NDArray[np.integer],
) -> dict[str, Any]:
    """Evaluate the best estimator on the holdout test set.

    Uses the fitted search object (which acts as the best estimator when
    refit=True) to predict on the holdout set and compute metrics.

    Args:
        search: Fitted GridSearchCV or RandomizedSearchCV with refit=True.
        X_test: Holdout test feature matrix.
        y_test: Holdout test target array.

    Returns:
        Dictionary containing:
            - 'accuracy': Holdout accuracy score.
            - 'predictions': Predicted labels.
            - 'classification_report': Text classification report.
            - 'confusion_matrix': Confusion matrix array.
            - 'holdout_score': Score from search.score().
    """
    # Predict using the search object (delegates to best_estimator_)
    y_pred = search.predict(X_test)

    # Compute metrics
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    holdout_score = search.score(X_test, y_test)

    logger.info("=" * 60)
    logger.info("HOLDOUT TEST SET EVALUATION")
    logger.info("=" * 60)
    logger.info("Holdout accuracy: %.4f", acc)
    logger.info("Holdout score (search.score): %.4f", holdout_score)
    logger.info("Best CV score was: %.4f", search.best_score_)

    cv_holdout_gap = search.best_score_ - holdout_score
    if abs(cv_holdout_gap) > 0.05:
        logger.warning(
            "CV-to-holdout gap: %.4f (CV=%.4f, holdout=%.4f)",
            cv_holdout_gap,
            search.best_score_,
            holdout_score,
        )
    else:
        logger.info("CV and holdout scores are consistent (gap=%.4f)", cv_holdout_gap)

    logger.info("\nClassification Report:\n%s", report)
    logger.info("Confusion Matrix:\n%s", cm)

    return {
        "accuracy": acc,
        "predictions": y_pred,
        "classification_report": report,
        "confusion_matrix": cm,
        "holdout_score": holdout_score,
    }
