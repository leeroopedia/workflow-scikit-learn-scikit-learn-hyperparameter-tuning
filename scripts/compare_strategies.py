#!/usr/bin/env python3
"""Compare GridSearchCV vs RandomizedSearchCV on the same problem.

Runs both search strategies and compares their results in terms of
best score found and computation time.

Usage:
    python scripts/compare_strategies.py --config config/default.yaml
    python scripts/compare_strategies.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import load_dataset, prepare_data
from src.evaluation.holdout import evaluate_on_holdout
from src.search.param_space import build_param_distributions, build_param_grid
from src.search.strategy import create_search, run_search
from src.utils.config import load_config
from src.utils.pipeline import build_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--classifier",
        type=str,
        choices=["logistic_regression", "svm", "random_forest", "gradient_boosting"],
        default=None,
        help="Override classifier from config",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    config = load_config(config_path)
    if args.classifier:
        config["pipeline"]["classifier"] = args.classifier

    classifier_name = config["pipeline"]["classifier"]

    # Load data once
    X, y = load_dataset(config["data"])
    X_train, X_test, y_train, y_test = prepare_data(
        X, y,
        test_size=config["data"].get("test_size", 0.2),
        random_state=config["data"].get("random_state", 42),
    )

    results = {}

    # --- Grid Search ---
    logger.info("=" * 60)
    logger.info("Running GridSearchCV...")
    logger.info("=" * 60)
    grid_config = config.copy()
    grid_config["search"] = {**config["search"], "strategy": "grid"}

    pipeline_grid = build_pipeline(grid_config)
    param_grid = build_param_grid(config, classifier_name)
    search_grid = create_search(pipeline_grid, param_grid, grid_config)

    t0 = time.time()
    search_grid = run_search(search_grid, X_train, y_train)
    grid_time = time.time() - t0

    grid_holdout = evaluate_on_holdout(search_grid, X_test, y_test)
    results["grid"] = {
        "best_cv_score": search_grid.best_score_,
        "holdout_accuracy": grid_holdout["accuracy"],
        "best_params": search_grid.best_params_,
        "time": grid_time,
        "n_candidates": len(search_grid.cv_results_["params"]),
    }

    # --- Randomized Search ---
    logger.info("=" * 60)
    logger.info("Running RandomizedSearchCV...")
    logger.info("=" * 60)
    random_config = config.copy()
    random_config["search"] = {**config["search"], "strategy": "random"}

    pipeline_random = build_pipeline(random_config)
    param_dists = build_param_distributions(config, classifier_name)
    search_random = create_search(pipeline_random, param_dists, random_config)

    t0 = time.time()
    search_random = run_search(search_random, X_train, y_train)
    random_time = time.time() - t0

    random_holdout = evaluate_on_holdout(search_random, X_test, y_test)
    results["random"] = {
        "best_cv_score": search_random.best_score_,
        "holdout_accuracy": random_holdout["accuracy"],
        "best_params": search_random.best_params_,
        "time": random_time,
        "n_candidates": len(search_random.cv_results_["params"]),
    }

    # --- Comparison ---
    logger.info("=" * 60)
    logger.info("COMPARISON: GridSearchCV vs RandomizedSearchCV")
    logger.info("=" * 60)
    logger.info("%-25s %15s %15s", "", "GridSearchCV", "RandomizedSearchCV")
    logger.info("-" * 60)
    logger.info(
        "%-25s %15d %15d",
        "Candidates evaluated",
        results["grid"]["n_candidates"],
        results["random"]["n_candidates"],
    )
    logger.info(
        "%-25s %15.4f %15.4f",
        "Best CV score",
        results["grid"]["best_cv_score"],
        results["random"]["best_cv_score"],
    )
    logger.info(
        "%-25s %15.4f %15.4f",
        "Holdout accuracy",
        results["grid"]["holdout_accuracy"],
        results["random"]["holdout_accuracy"],
    )
    logger.info(
        "%-25s %14.2fs %14.2fs",
        "Search time",
        results["grid"]["time"],
        results["random"]["time"],
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
