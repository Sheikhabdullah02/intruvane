"""
make_figures.py
----------------
Generates the result figures:
  - results/figures/model_comparison.png      (bar chart: accuracy/precision/recall/f1)
  - results/figures/confusion_matrix_<model>.png  (one per trained model)
  - results/figures/roc_curves.png             (all models on one ROC plot)
  - results/figures/pr_curves.png              (all models on one PR plot)

Run this AFTER ml_train.py has produced results/models/*.joblib and
results/ml_comparison_table.csv.

Usage:
    python src/make_figures.py --data-dir data/processed --results-dir results
"""
import argparse
import glob
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                              PrecisionRecallDisplay, confusion_matrix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    fig_dir = os.path.join(args.results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    X_test = pd.read_csv(f"{args.data_dir}/X_test.csv")
    y_test = pd.read_csv(f"{args.data_dir}/y_test.csv")["y"].values

    model_paths = sorted(glob.glob(f"{args.results_dir}/models/*.joblib"))
    if not model_paths:
        raise SystemExit(f"No trained models found in {args.results_dir}/models/. Run ml_train.py first.")

    models = {}
    for p in model_paths:
        name = os.path.splitext(os.path.basename(p))[0]
        models[name] = joblib.load(p)
    print(f"Loaded models: {list(models.keys())}")

    # 1. Comparison bar chart ------------------------------------------------
    table_path = f"{args.results_dir}/ml_comparison_table.csv"
    if os.path.exists(table_path):
        df = pd.read_csv(table_path, index_col=0)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        df[["accuracy", "precision", "recall", "f1"]].plot(kind="bar", ax=axes[0])
        axes[0].set_title("Detection quality by model")
        axes[0].set_ylim(0, 1.05)
        axes[0].tick_params(axis="x", rotation=30)
        axes[0].legend(loc="lower right")

        if "false_alarm_rate" in df.columns:
            df[["false_alarm_rate"]].plot(kind="bar", ax=axes[1], legend=False, color="tab:red")
            axes[1].set_title("False alarm rate by model (lower is better)")
            axes[1].tick_params(axis="x", rotation=30)

        plt.tight_layout()
        out = f"{fig_dir}/model_comparison.png"
        plt.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Saved {out}")
    else:
        print(f"WARNING: {table_path} not found, skipping comparison chart.")

    # 2. Confusion matrix per model ------------------------------------------
    for name, model in models.items():
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4.5))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Attack"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Confusion Matrix — {name}")
        plt.tight_layout()
        out = f"{fig_dir}/confusion_matrix_{name}.png"
        plt.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Saved {out}")

    # 3. ROC curves, all models on one axis ----------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_title("ROC Curves — all models")
    ax.legend(fontsize=8)
    plt.tight_layout()
    out = f"{fig_dir}/roc_curves.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")

    # 4. Precision-Recall curves, all models on one axis ---------------------
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.set_title("Precision-Recall Curves — all models")
    ax.legend(fontsize=8)
    plt.tight_layout()
    out = f"{fig_dir}/pr_curves.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")

    print(f"\nAll figures saved to {fig_dir}/")


if __name__ == "__main__":
    main()
