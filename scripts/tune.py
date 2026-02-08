#!/usr/bin/env python3
"""Run the full hyperparameter tuning workflow.

This is the main entry point. It executes all six steps of the workflow:
  1. Load dataset and split into train/holdout sets
  2. Build the parameter space
  3. Configure the search strategy (Grid or Randomized)
  4. Execute the search with cross-validation
  5. Analyze the results
  6. Evaluate the best model on the holdout set

Usage:
    python scripts/tune.py --config config/default.yaml
    python scripts/tune.py --config config/default.yaml --strategy random
    python scripts/tune.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import load_dataset, prepare_data
from src.evaluation.analysis import analyze_cv_results, print_best_params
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
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=["grid", "random"],
        default=None,
        help="Override search strategy from config",
    )
    parser.add_argument(
        "--classifier",
        type=str,
        choices=["logistic_regression", "svm", "random_forest", "gradient_boosting"],
        default=None,
        help="Override classifier from config",
    )
    parser.add_argument(
        "--scoring",
        type=str,
        default=None,
        help="Override scoring metric from config (e.g., accuracy, f1_weighted, roc_auc)",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=None,
        help="Override number of CV folds from config",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of top results to display (default: 10)",
    )
    args = parser.parse_args()

    # Resolve config path relative to project root
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    # --- Step 0: Load configuration ---
    logger.info("Loading configuration from %s", config_path)
    config = load_config(config_path)

    # Apply CLI overrides
    if args.strategy:
        config["search"]["strategy"] = args.strategy
    if args.classifier:
        config["pipeline"]["classifier"] = args.classifier
    if args.scoring:
        config["search"]["scoring"] = args.scoring
    if args.cv_folds:
        config["search"]["cv_folds"] = args.cv_folds

    classifier_name = config["pipeline"]["classifier"]
    strategy = config["search"]["strategy"]

    logger.info("=" * 60)
    logger.info("HYPERPARAMETER TUNING WORKFLOW")
    logger.info("Classifier: %s | Strategy: %s | Scoring: %s",
                classifier_name, strategy, config["search"]["scoring"])
    logger.info("=" * 60)

    # --- Step 1: Prepare Estimator and Data ---
    logger.info("[Step 1/6] Loading dataset and preparing data...")
    X, y = load_dataset(config["data"])
    X_train, X_test, y_train, y_test = prepare_data(
        X, y,
        test_size=config["data"].get("test_size", 0.2),
        random_state=config["data"].get("random_state", 42),
    )
    pipeline = build_pipeline(config)

    # --- Step 2: Define Parameter Space ---
    logger.info("[Step 2/6] Building parameter space...")
    if strategy == "grid":
        param_space = build_param_grid(config, classifier_name)
    else:
        param_space = build_param_distributions(config, classifier_name)

    # --- Step 3: Configure Search Strategy ---
    logger.info("[Step 3/6] Configuring %s search...", strategy)
    search = create_search(pipeline, param_space, config)

    # --- Step 4: Execute Search ---
    logger.info("[Step 4/6] Executing search...")
    search = run_search(search, X_train, y_train)

    # --- Step 5: Analyze Results ---
    logger.info("[Step 5/6] Analyzing results...")
    results_df = analyze_cv_results(search, top_n=args.top_n)
    best_params = print_best_params(search)

    # --- Step 6: Evaluate on Holdout Set ---
    logger.info("[Step 6/6] Evaluating on holdout test set...")
    holdout_results = evaluate_on_holdout(search, X_test, y_test)

    logger.info("Workflow completed successfully.")


if __name__ == "__main__":
    main()
