
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix)


def correlate_alerts(meta_test: pd.DataFrame, alerts: pd.DataFrame) -> np.ndarray:
    """
    Returns a boolean array (len == len(meta_test)) marking which test flows
    have a matching Snort alert.

    LIMITATION: the public IDS2025.xlsx release
    used here has NO src_ip/dst_ip/timestamp columns -- CICFlowMeter's IP
    and time fields were stripped before publication. A full 5-tuple + time-window join
    is therefore not possible on this data. This function
    instead correlates on (Destination Port, Protocol) only -- a much
    coarser proxy that will over-match (many benign and attack flows share
    a dst port, e.g. 80/443). Treat hybrid results from this function as
    illustrative of the fusion *logic*, not a faithful reproduction of a
    real Snort/flow correlation.
    """
    meta = meta_test.copy().reset_index(drop=True)
    alerts = alerts.copy()

    # Normalize alerts to the dataset's column names/types, regardless of
    # whether they came from simulate_alerts() ("Destination Port"/
    # "Protocol") or parse_snort_json() (real Snort output: "dst_port" as
    # int, "protocol" as a string like "TCP"/"UDP").
    if "dst_port" in alerts.columns:
        alerts = alerts.rename(columns={"dst_port": "Destination Port"})
    if "protocol" in alerts.columns:
        alerts = alerts.rename(columns={"protocol": "Protocol"})

    # IDS2025's Protocol column is the IANA protocol number (6=TCP, 17=UDP),
    # but real Snort JSON reports "proto" as a string. Map to match.
    proto_name_to_num = {"TCP": 6, "UDP": 17, "ICMP": 1}
    if not pd.api.types.is_numeric_dtype(alerts["Protocol"]):
        alerts["Protocol"] = alerts["Protocol"].map(proto_name_to_num).fillna(alerts["Protocol"])

    alerts["Destination Port"] = pd.to_numeric(alerts["Destination Port"], errors="coerce")
    alerts["Protocol"] = pd.to_numeric(alerts["Protocol"], errors="coerce")

    key = ["Destination Port", "Protocol"]
    alert_keys = set(map(tuple, alerts[key].dropna().values))
    matched = meta[key].apply(tuple, axis=1).isin(alert_keys)
    return matched.values.astype(bool)


def fuse(snort_flags: np.ndarray, ml_proba: np.ndarray, strategy: str,
         threshold: float, weight: float = 0.6) -> np.ndarray:
    ml_flag = ml_proba > threshold
    if strategy == "or":
        return snort_flags | ml_flag
    elif strategy == "and":
        return snort_flags & ml_flag
    elif strategy == "weighted":
        fused_score = weight * snort_flags.astype(float) + (1 - weight) * ml_proba
        return fused_score > threshold
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def evaluate(y_true, y_pred_bool) -> dict:
    y_pred = y_pred_bool.astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "false_alarm_rate": far,
        "confusion_matrix": cm.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--alerts", default="data/snort_alerts.csv")
    ap.add_argument("--model", default="results/models/random_forest.joblib")
    ap.add_argument("--strategy", choices=["or", "and", "weighted"], default="or")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--weight", type=float, default=0.6, help="Snort weight for 'weighted' strategy")
    ap.add_argument("--out", default="results/hybrid_eval.json")
    args = ap.parse_args()

    X_test = pd.read_csv(f"{args.data_dir}/X_test.csv")
    y_test = pd.read_csv(f"{args.data_dir}/y_test.csv")["y"].values
    meta_test = pd.read_csv(f"{args.data_dir}/meta_test.csv")
    alerts = pd.read_csv(args.alerts)

    model = joblib.load(args.model)
    ml_proba = model.predict_proba(X_test)[:, 1]

    snort_flags = correlate_alerts(meta_test, alerts)
    fused_pred = fuse(snort_flags, ml_proba, args.strategy, args.threshold, args.weight)

    results = {
        "strategy": args.strategy,
        "threshold": args.threshold,
        "snort_alone": evaluate(y_test, snort_flags),
        "ml_alone": evaluate(y_test, ml_proba > args.threshold),
        "hybrid_fused": evaluate(y_test, fused_pred),
    }

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()