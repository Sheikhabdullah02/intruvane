"""
ml_train.py
-----------
Trains and tunes Random Forest, XGBoost, Decision
Tree, SVM (RBF) and Logistic Regression with stratified 5-fold CV and
randomized search, then saves each fitted model plus a metrics table.

Note on XGBoost: if the `xgboost` package is not installed in your
environment, this script automatically substitutes scikit-learn's
HistGradientBoostingClassifier so the pipeline still runs end-to-end.
Install `xgboost` to
train the real XGBoost model.

Usage:
    python src/ml_train.py --data-dir data/processed --out-dir results
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score,
                              confusion_matrix)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def get_search_spaces(seed: int, cv_folds: int = 5):
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    models = {}

    models["decision_tree"] = (
        DecisionTreeClassifier(random_state=seed),
        {"max_depth": randint(3, 30), "min_samples_split": randint(2, 20)},
    )

    models["random_forest"] = (
        RandomForestClassifier(random_state=seed, n_jobs=-1),
        {
            "n_estimators": randint(100, 500),
            "max_depth": randint(5, 40),
            "min_samples_split": randint(2, 20),
        },
    )

    models["logistic_regression"] = (
        LogisticRegression(max_iter=2000, random_state=seed),
        {"C": uniform(0.01, 10)},
    )

    # SVM (RBF) scales poorly (~O(n^2)-O(n^3)) -- cap training subset size
    # via --svm-max-samples if the full training set is large.
    models["svm_rbf"] = (
        SVC(kernel="rbf", probability=True, random_state=seed),
        {"C": uniform(0.1, 10), "gamma": uniform(0.001, 0.5)},
    )

    if HAS_XGB:
        models["xgboost"] = (
            XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=-1),
            {
                "n_estimators": randint(100, 500),
                "max_depth": randint(3, 12),
                "learning_rate": uniform(0.01, 0.3),
                "subsample": uniform(0.6, 0.4),
            },
        )
    else:
        # fallback so the "XGBoost" slot in the comparison table is still populated
        models["xgboost_fallback_histgb"] = (
            HistGradientBoostingClassifier(random_state=seed),
            {"max_depth": randint(3, 12), "learning_rate": uniform(0.01, 0.3)},
        )

    return models, cv


def evaluate(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "false_alarm_rate": far,
        "roc_auc": roc_auc_score(y_test, y_proba),
        "pr_auc": average_precision_score(y_test, y_proba),
        "confusion_matrix": cm.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--n-iter", type=int, default=20, help="RandomizedSearchCV n_iter")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--svm-max-samples", type=int, default=8000,
                     help="Subsample training set for SVM only (RBF SVM doesn't scale to 70k+ rows in reasonable time)")
    ap.add_argument("--models", nargs="*", default=None,
                     help="Subset of model keys to run (default: all)")
    ap.add_argument("--cv-folds", type=int, default=5)
    args = ap.parse_args()

    os.makedirs(f"{args.out_dir}/models", exist_ok=True)

    X_train = pd.read_csv(f"{args.data_dir}/X_train.csv")
    X_test = pd.read_csv(f"{args.data_dir}/X_test.csv")
    y_train = pd.read_csv(f"{args.data_dir}/y_train.csv")["y"].values
    y_test = pd.read_csv(f"{args.data_dir}/y_test.csv")["y"].values

    models, cv = get_search_spaces(args.seed, cv_folds=args.cv_folds)
    if args.models:
        models = {k: v for k, v in models.items() if k in args.models}
    all_metrics = {}

    for name, (estimator, param_dist) in models.items():
        print(f"\n=== Tuning {name} ===")
        t0 = time.time()

        if name == "svm_rbf" and len(X_train) > args.svm_max_samples:
            rng = np.random.default_rng(args.seed)
            idx = rng.choice(len(X_train), args.svm_max_samples, replace=False)
            X_fit, y_fit = X_train.iloc[idx], y_train[idx]
            print(f"(subsampled SVM training set to {args.svm_max_samples} rows for tractability)")
        else:
            X_fit, y_fit = X_train, y_train

        search = RandomizedSearchCV(
            estimator, param_dist, n_iter=args.n_iter, cv=cv,
            scoring="f1", random_state=args.seed, n_jobs=-1, error_score="raise",
        )
        search.fit(X_fit, y_fit)
        train_time = time.time() - t0

        best_model = search.best_estimator_

        t1 = time.time()
        metrics = evaluate(best_model, X_test, y_test)
        infer_time_ms = (time.time() - t1) / len(X_test) * 1000

        metrics["train_time_s"] = train_time
        metrics["inference_time_ms_per_flow"] = infer_time_ms
        metrics["best_params"] = search.best_params_
        all_metrics[name] = metrics

        joblib.dump(best_model, f"{args.out_dir}/models/{name}.joblib")
        print(f"{name}: F1={metrics['f1']:.4f} Recall={metrics['recall']:.4f} "
              f"FAR={metrics['false_alarm_rate']:.4f} ({train_time:.1f}s train)")

    # Merge with any previously-saved metrics (so running --models subsets
    # across multiple invocations accumulates a full comparison table).
    metrics_path = f"{args.out_dir}/ml_metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            existing = json.load(f)
        existing.update(all_metrics)
        all_metrics = existing

    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)

    summary = pd.DataFrame(all_metrics).T[
        ["accuracy", "precision", "recall", "f1", "false_alarm_rate", "roc_auc",
         "pr_auc", "train_time_s", "inference_time_ms_per_flow"]
    ]
    summary.to_csv(f"{args.out_dir}/ml_comparison_table.csv")
    print("\n=== Comparison table ===")
    print(summary.round(4))
    print(f"\nSaved models to {args.out_dir}/models/, metrics to {args.out_dir}/ml_metrics.json")


if __name__ == "__main__":
    main()
