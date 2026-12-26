"""
make_shap_plots.py
-------------------
Produces SHAP summary and bar
plots for a chosen trained model (default: chosen with --model).

Note on speed: SHAP's TreeExplainer is fast and exact for tree-based
models (Random Forest, Decision Tree, XGBoost, HistGradientBoosting).
For SVM/Logistic Regression it falls back to KernelExplainer, which is
much slower -- a background/sample size is capped below to keep this
tractable; increase --sample-size for a smoother plot once you've
confirmed it runs.

Usage:
    python src/make_shap_plots.py --model results/models/random_forest.joblib \
        --data-dir data/processed --out-dir results/figures
"""
import argparse
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to a .joblib model, e.g. results/models/random_forest.joblib")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out-dir", default="results/figures")
    ap.add_argument("--sample-size", type=int, default=500,
                     help="Number of test rows to explain (SHAP can be slow on the full test set)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model_name = os.path.splitext(os.path.basename(args.model))[0]

    model = joblib.load(args.model)
    X_test = pd.read_csv(f"{args.data_dir}/X_test.csv")

    X_sample = X_test.sample(n=min(args.sample_size, len(X_test)), random_state=42)

    print(f"Computing SHAP values for {model_name} on {len(X_sample)} rows...")

    tree_based = any(k in model_name.lower() for k in
                      ["forest", "tree", "xgboost", "gb", "gradient"])

    if tree_based:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        # binary classifiers may return a list [class0, class1] -- take the "Attack" class
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    else:
        background = shap.sample(X_test, 100, random_state=42)
        explainer = shap.KernelExplainer(model.predict_proba, background)
        sv = explainer.shap_values(X_sample, nsamples=100)
        shap_values = sv[1] if isinstance(sv, list) else sv

    # Summary (beeswarm) plot
    plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title(f"SHAP Summary — {model_name}")
    plt.tight_layout()
    out1 = f"{args.out_dir}/shap_summary_{model_name}.png"
    plt.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out1}")

    # Bar (mean |SHAP|) plot
    plt.figure(figsize=(8, 7))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    plt.title(f"SHAP Feature Importance — {model_name}")
    plt.tight_layout()
    out2 = f"{args.out_dir}/shap_bar_{model_name}.png"
    plt.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out2}")


if __name__ == "__main__":
    main()
