"""Tests for the hyperparameter tuning workflow."""

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import load_dataset, prepare_data
from src.search.param_space import build_param_grid
from src.search.strategy import create_search, run_search
from src.evaluation.analysis import analyze_cv_results, print_best_params
from src.evaluation.holdout import evaluate_on_holdout
from src.utils.config import load_config
from src.utils.pipeline import build_pipeline


@pytest.fixture
def config():
    """Load the default configuration."""
    return load_config(PROJECT_ROOT / "config" / "default.yaml")


@pytest.fixture
def small_config(config):
    """Configuration tuned for fast test execution."""
    config["data"]["dataset"] = "iris"
    config["pipeline"]["classifier"] = "logistic_regression"
    config["search"]["cv_folds"] = 3
    config["search"]["verbose"] = 0
    config["param_grids"]["logistic_regression"] = {
        "classifier__C": [0.1, 1.0],
        "classifier__solver": ["lbfgs"],
        "classifier__max_iter": [200],
    }
    return config


class TestDataLoading:
    def test_load_iris(self):
        X, y = load_dataset({"dataset": "iris"})
        assert X.shape == (150, 4)
        assert y.shape == (150,)

    def test_load_breast_cancer(self):
        X, y = load_dataset({"dataset": "breast_cancer"})
        assert X.shape[0] == 569
        assert y.shape[0] == 569

    def test_load_synthetic(self):
        cfg = {
            "dataset": "synthetic",
            "random_state": 42,
            "synthetic": {
                "n_samples": 200,
                "n_features": 10,
                "n_informative": 5,
                "n_classes": 2,
            },
        }
        X, y = load_dataset(cfg)
        assert X.shape == (200, 10)

    def test_unknown_dataset(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            load_dataset({"dataset": "nonexistent"})

    def test_prepare_data_shapes(self):
        X = np.random.rand(100, 5)
        y = np.array([0, 1] * 50)
        X_train, X_test, y_train, y_test = prepare_data(X, y, test_size=0.2)
        assert X_train.shape[0] == 80
        assert X_test.shape[0] == 20


class TestPipeline:
    def test_build_svm_pipeline(self, config):
        config["pipeline"]["classifier"] = "svm"
        pipe = build_pipeline(config)
        assert len(pipe.steps) == 2
        assert pipe.steps[0][0] == "scaler"
        assert pipe.steps[1][0] == "classifier"

    def test_build_no_scaler(self, config):
        config["pipeline"]["scaler"] = "none"
        pipe = build_pipeline(config)
        assert len(pipe.steps) == 1

    def test_unknown_classifier(self, config):
        config["pipeline"]["classifier"] = "xgboost"
        with pytest.raises(ValueError, match="Unknown classifier"):
            build_pipeline(config)


class TestEndToEnd:
    def test_grid_search_workflow(self, small_config):
        """Test the full workflow with a small grid search."""
        X, y = load_dataset(small_config["data"])
        X_train, X_test, y_train, y_test = prepare_data(X, y, test_size=0.2)

        pipeline = build_pipeline(small_config)
        param_grid = build_param_grid(small_config, "logistic_regression")
        search = create_search(pipeline, param_grid, small_config)
        search = run_search(search, X_train, y_train)

        assert hasattr(search, "best_params_")
        assert hasattr(search, "best_score_")
        assert search.best_score_ > 0.5

        results_df = analyze_cv_results(search, top_n=3)
        assert len(results_df) > 0

        best_params = print_best_params(search)
        assert isinstance(best_params, dict)

        holdout = evaluate_on_holdout(search, X_test, y_test)
        assert holdout["accuracy"] > 0.5
        assert "classification_report" in holdout
