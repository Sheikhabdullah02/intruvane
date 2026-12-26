"""
mcnemar_test.py
----------------
McNemar's test comparing two classifiers' predictions on the SAME test set.

McNemar's test looks only at the disagreements between two classifiers:
  b = # test cases model A got right and model B got wrong
  c = # test cases model A got wrong and model B got right
A significant result (p < 0.05) means the two models' error patterns
differ in a way unlikely to be due to chance -- i.e. one is genuinely
better, not just luck of the split.

Usage (compare two specific models):
    python src/mcnemar_test.py --data-dir data/processed \
        --model-a results/models/random_forest.joblib \
        --model-b results/models/xgboost.joblib

Usage (compare ALL trained models pairwise, save a results table):
    python src/mcnemar_test.py --data-dir data/processed --all --out results/mcnemar_results.csv
"""
import argparse
import glob
import itertools
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2, binom


def run_mcnemar(y_true, pred_a, pred_b, exact=None):
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)

    n11 = int(np.sum(correct_a & correct_b))    # both right
    n10 = int(np.sum(correct_a & ~correct_b))   # A right, B wrong
    n01 = int(np.sum(~correct_a & correct_b))   # A wrong, B right
    n00 = int(np.sum(~correct_a & ~correct_b))  # both wrong

    n_discordant = n10 + n01
    use_exact = exact if exact is not None else n_discordant < 25

    if n_discordant == 0:
        statistic, p_value, test_type = 0.0, 1.0, "no_discordant_pairs"
    elif use_exact:
        # exact two-sided binomial test, p=0.5, on the discordant pairs
        k = min(n10, n01)
        p_value = min(1.0, 2 * binom.cdf(k, n_discordant, 0.5))
        statistic = float(k)
        test_type = "exact_binomial"
    else:
        # chi-square with continuity correction (standard McNemar's)
        statistic = (abs(n10 - n01) - 1) ** 2 / n_discordant
        p_value = 1 - chi2.cdf(statistic, df=1)
        test_type = "chi_square_corrected"

    return {
        "n_both_correct": n11, "n_a_only_correct": n10,
        "n_b_only_correct": n01, "n_both_wrong": n00,
        "statistic": float(statistic), "p_value": float(p_value),
        "significant_at_0.05": bool(p_value < 0.05),
        "test_type": test_type,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--model-a", help="Path to first model .joblib")
    ap.add_argument("--model-b", help="Path to second model .joblib")
    ap.add_argument("--all", action="store_true", help="Run all pairwise comparisons among results/models/*.joblib")
    ap.add_argument("--out", default="results/mcnemar_results.csv")
    args = ap.parse_args()

    X_test = pd.read_csv(f"{args.data_dir}/X_test.csv")
    y_test = pd.read_csv(f"{args.data_dir}/y_test.csv")["y"].values

    if args.all:
        model_paths = sorted(glob.glob(f"{args.results_dir}/models/*.joblib"))
        names = [os.path.splitext(os.path.basename(p))[0] for p in model_paths]
        preds = {n: joblib.load(p).predict(X_test) for n, p in zip(names, model_paths)}

        rows = []
        for name_a, name_b in itertools.combinations(names, 2):
            res = run_mcnemar(y_test, preds[name_a], preds[name_b])
            res["model_a"] = name_a
            res["model_b"] = name_b
            rows.append(res)
            sig = "SIGNIFICANT" if res["significant_at_0.05"] else "not significant"
            print(f"{name_a} vs {name_b}: p={res['p_value']:.4f} ({sig})")

        out_df = pd.DataFrame(rows)[
            ["model_a", "model_b", "n_both_correct", "n_a_only_correct",
             "n_b_only_correct", "n_both_wrong", "statistic", "p_value",
             "significant_at_0.05", "test_type"]
        ]
        out_df.to_csv(args.out, index=False)
        print(f"\nSaved all pairwise results to {args.out}")

    else:
        if not (args.model_a and args.model_b):
            raise SystemExit("Pass --model-a and --model-b, or use --all")
        model_a = joblib.load(args.model_a)
        model_b = joblib.load(args.model_b)
        pred_a = model_a.predict(X_test)
        pred_b = model_b.predict(X_test)
        res = run_mcnemar(y_test, pred_a, pred_b)
        for k, v in res.items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
