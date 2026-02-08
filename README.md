# Scikit-learn Hyperparameter Tuning Workflow

> Systematic hyperparameter optimization using GridSearchCV and RandomizedSearchCV with cross-validation.

## Overview

### What is this?

A structured, end-to-end workflow for finding the best hyperparameter configuration for scikit-learn models. It wraps your estimator in a pipeline, defines a search space, runs cross-validated search, and evaluates the winning model on a holdout test set.

### Why use this?

Manually trying different hyperparameters is tedious and unreliable. This workflow automates the process using scikit-learn's built-in search tools, ensuring:

- All combinations are evaluated fairly with cross-validation
- Preprocessing is included in the search to prevent data leakage
- Results are logged and ranked for easy comparison
- The best model is automatically refitted and evaluated on held-out data

### When to use this?

Use this when you have a scikit-learn estimator whose default parameters are unlikely to be optimal for your dataset — which is most real-world situations.

**Example use cases:**

- Tuning SVM regularization (`C`) and kernel parameters for a classification task
- Finding optimal tree depth and number of estimators for a Random Forest
- Comparing grid search (exhaustive) vs randomized search (sampling) on the same problem
- Running a quick hyperparameter sweep before deploying a model

---

## Quick Start

### Prerequisites

- Python 3.10+
- scikit-learn, numpy, scipy, pandas, pyyaml

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-scikit-learn-scikit-learn-hyperparameter-tuning.git
cd workflow-scikit-learn-scikit-learn-hyperparameter-tuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run grid search with default config (SVM on breast cancer dataset)
python scripts/tune.py --config config/default.yaml

# Use randomized search instead
python scripts/tune.py --config config/default.yaml --strategy random

# Switch classifier
python scripts/tune.py --config config/default.yaml --classifier random_forest

# Compare grid vs randomized search
python scripts/compare_strategies.py --config config/default.yaml
```

---

## Project Structure

```
workflow-scikit-learn-scikit-learn-hyperparameter-tuning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters and search settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py            # Dataset loading and train/test splitting
│   ├── search/
│   │   ├── __init__.py
│   │   ├── param_space.py        # Parameter grid and distribution builders
│   │   └── strategy.py           # GridSearchCV / RandomizedSearchCV setup
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── analysis.py           # CV result analysis and ranking
│   │   └── holdout.py            # Holdout test set evaluation
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading
│       └── pipeline.py           # Pipeline construction
├── scripts/
│   ├── tune.py                   # Main entry point — runs the full workflow
│   └── compare_strategies.py     # Grid vs Randomized comparison script
└── tests/
    ├── __init__.py
    └── test_workflow.py           # Unit and integration tests
```

**Why this structure?** The workflow has four distinct concerns — data loading, search execution, result evaluation, and configuration — so each gets its own module under `src/`. Scripts in `scripts/` provide CLI entry points that compose these modules. This keeps the logic testable and reusable independently.

---

## Configuration

All settings live in `config/default.yaml`. You can create additional YAML files for different experiments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.dataset` | Dataset to use (`iris`, `digits`, `wine`, `breast_cancer`, `synthetic`) | `breast_cancer` |
| `data.test_size` | Fraction reserved for holdout test | `0.2` |
| `pipeline.scaler` | Preprocessing scaler (`standard`, `minmax`, `robust`, `none`) | `standard` |
| `pipeline.classifier` | Classifier to tune (`logistic_regression`, `svm`, `random_forest`, `gradient_boosting`) | `svm` |
| `search.strategy` | Search method (`grid` or `random`) | `grid` |
| `search.scoring` | Evaluation metric (`accuracy`, `f1`, `f1_weighted`, `roc_auc`, etc.) | `accuracy` |
| `search.cv_folds` | Number of cross-validation folds | `5` |
| `search.n_jobs` | Parallel jobs (`-1` for all cores) | `-1` |
| `search.random.n_iter` | Number of samples for RandomizedSearchCV | `50` |

### Parameter Grids

Parameter grids are defined per classifier in the config file using scikit-learn's double-underscore notation for pipeline parameters:

```yaml
param_grids:
  svm:
    classifier__C: [0.1, 1.0, 10.0, 100.0]
    classifier__kernel: ["linear", "rbf", "poly"]
    classifier__gamma: ["scale", "auto"]
```

For randomized search, distributions can be specified:

```yaml
param_distributions:
  svm:
    classifier__C:
      distribution: "loguniform"
      low: 0.01
      high: 1000.0
```

Supported distributions: `loguniform`, `uniform`, `randint`.

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six steps, matching the scikit-learn hyperparameter tuning pattern:

1. **Prepare Estimator and Data** — Load dataset, split into train/holdout, build a preprocessing pipeline
2. **Define Parameter Space** — Convert config into a `ParameterGrid` (grid) or distribution dict (random)
3. **Configure Search Strategy** — Create `GridSearchCV` or `RandomizedSearchCV` with scoring, CV, and parallelism settings
4. **Execute Search** — Fit the search object on training data; all candidates are evaluated via cross-validation
5. **Analyze Results** — Inspect `cv_results_`, `best_params_`, and `best_score_`; check for overfitting
6. **Evaluate on Holdout Set** — Predict on the held-out test set using the refitted best model

### CLI Overrides

The `tune.py` script accepts several flags to override config values:

```bash
python scripts/tune.py \
  --config config/default.yaml \
  --strategy random \
  --classifier random_forest \
  --scoring f1_weighted \
  --cv-folds 10 \
  --top-n 15
```

### Comparing Strategies

The `compare_strategies.py` script runs both GridSearchCV and RandomizedSearchCV on the same data and prints a side-by-side comparison:

```bash
python scripts/compare_strategies.py --config config/default.yaml --classifier svm
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Syntax Check

```bash
python -m py_compile scripts/tune.py
python -m py_compile scripts/compare_strategies.py
```

---

## References

- [Scikit-learn: Tuning the hyper-parameters of an estimator](https://scikit-learn.org/stable/modules/grid_search.html)
- [Scikit-learn: Model selection and evaluation](https://scikit-learn.org/stable/model_selection.html)
- [GridSearchCV API](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
- [RandomizedSearchCV API](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html)
- [Source repository: scikit-learn](https://github.com/scikit-learn/scikit-learn)

---

## License

This project is provided under the BSD 3-Clause License, consistent with scikit-learn.
