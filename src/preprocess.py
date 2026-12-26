"""
preprocess.py
--------------
Prepares the flow data:
- cleaning, duplicate removal
- handling infinity / null values
- label encoding
- feature scaling (StandardScaler)
- stratified 80/20 train/test split (seed=42, reproducible)

Usage:
    python src/preprocess.py --in data/ids2025_raw.csv --out-dir data/processed
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --- Real IDS2025.xlsx schema (Panigrahi & Borah, 2025) ---
# NOTE: this release has NO src_ip/dst_ip/timestamp columns -- only
# Source Port / Destination Port / Protocol survive from the 5-tuple.
# That breaks the flow<->Snort-alert time-window join, so
# hybrid_fusion.py correlates on port+protocol only,
# which is weaker.
LABEL_COL = "newLabel"
NON_FEATURE_COLS = ["Source Port", "Destination Port", "Protocol", LABEL_COL]


def load_and_clean(path: str) -> pd.DataFrame:
    if path.endswith(".xlsx"):
        df = pd.read_excel(path, sheet_name="sample_91830_without_text_field")
    else:
        df = pd.read_csv(path)

    before = len(df)
    df = df.drop_duplicates()
    dup_removed = before - len(df)

    # infinities -> NaN, then impute
    df = df.replace([np.inf, -np.inf], np.nan)

    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    n_missing = df[feature_cols].isna().sum().sum()
    for col in feature_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    print(f"Removed {dup_removed} duplicate rows; imputed {n_missing} missing/infinite values.")
    return df


def split_and_scale(df: pd.DataFrame, seed: int = 42):
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]

    # Binary framing (primary): Normal -> 0,
    # every attack category -> 1. Multi-class label kept alongside for the
    # breakdown by attack type.
    y_binary = (df[LABEL_COL] != "Normal").astype(int).values
    le_classes = ["Normal", "Attack"]

    X = df[feature_cols].copy()

    X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
        X, y_binary, df[NON_FEATURE_COLS],
        test_size=0.20, random_state=seed, stratify=y_binary,
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_cols, index=X_test.index)

    return {
        "X_train": X_train_scaled, "X_test": X_test_scaled,
        "y_train": y_train, "y_test": y_test,
        "meta_train": meta_train, "meta_test": meta_test,
        "label_classes": le_classes,
        "feature_cols": feature_cols,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default="data/ids2025_raw.csv")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = load_and_clean(args.in_path)
    bundle = split_and_scale(df, seed=args.seed)

    bundle["X_train"].to_csv(f"{args.out_dir}/X_train.csv", index=False)
    bundle["X_test"].to_csv(f"{args.out_dir}/X_test.csv", index=False)
    pd.Series(bundle["y_train"], name="y").to_csv(f"{args.out_dir}/y_train.csv", index=False)
    pd.Series(bundle["y_test"], name="y").to_csv(f"{args.out_dir}/y_test.csv", index=False)
    bundle["meta_train"].to_csv(f"{args.out_dir}/meta_train.csv", index=False)
    bundle["meta_test"].to_csv(f"{args.out_dir}/meta_test.csv", index=False)

    with open(f"{args.out_dir}/schema.json", "w") as f:
        json.dump({"label_classes": bundle["label_classes"], "feature_cols": bundle["feature_cols"]}, f, indent=2)

    print(f"Train: {bundle['X_train'].shape}, Test: {bundle['X_test'].shape}")
    print(f"Label classes (index order): {bundle['label_classes']}")
    print(f"Wrote processed splits to {args.out_dir}/")


if __name__ == "__main__":
    main()
