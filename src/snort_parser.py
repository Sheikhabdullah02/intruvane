"""
snort_parser.py
----------------
Parses Snort 3 EVE/JSON alert logs (alert_json.txt) or Suricata eve.json
into a flat DataFrame keyed by the 5-tuple + timestamp, so alerts can be
correlated with the flow-based ML dataset (see hybrid_fusion.py).

Real Snort alert_json.txt lines look like (one JSON object per line):
{"timestamp":"2026-08-01T12:03:11.123456","src_ap":"192.168.1.55:51422",
 "dst_ap":"192.168.1.10:80","proto":"TCP","sid":1000001,
 "msg":"IDS2025 Possible BruteForce Web Attack", ...}

This module also includes a synthetic alert generator so you can test the
fusion logic before Snort is fully installed/configured.

Usage:
    python src/snort_parser.py --in /var/log/snort/alert_json.txt --out data/snort_alerts.csv
    python src/snort_parser.py --simulate data/processed/meta_test.csv --out data/snort_alerts.csv
"""
import argparse
import json

import numpy as np
import pandas as pd


def parse_snort_json(path: str) -> pd.DataFrame:
    """Parse a real Snort/Suricata line-delimited JSON alert file."""
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            src_ip, src_port = rec.get("src_ap", ":").split(":")
            dst_ip, dst_port = rec.get("dst_ap", ":").split(":")
            rows.append({
                "timestamp": rec.get("timestamp"),
                "src_ip": src_ip, "dst_ip": dst_ip,
                "src_port": int(src_port) if src_port else None,
                "dst_port": int(dst_port) if dst_port else None,
                "protocol": rec.get("proto"),
                "sid": rec.get("sid"),
                "msg": rec.get("msg"),
            })
    return pd.DataFrame(rows)


def simulate_alerts(meta_path: str, detection_rate: float = 0.6, fp_rate: float = 0.02,
                     seed: int = 42) -> pd.DataFrame:
    """
    Simulate Snort's behaviour against a labelled flow set: fires on a
    `detection_rate` fraction of true attacks (known-signature recall) and a
    `fp_rate` fraction of benign flows (false positives) -- rough numbers
    only, for pipeline testing. Replace with parse_snort_json() once real
    Snort logs exist.

    NOTE: the public IDS2025.xlsx release has no src_ip/dst_ip/timestamp, so
    this simulator (and hybrid_fusion.py's correlate_alerts) key on
    Destination Port + Protocol only -- see the limitation note in
    hybrid_fusion.py.
    """
    rng = np.random.default_rng(seed)
    meta = pd.read_csv(meta_path)
    fires = np.zeros(len(meta), dtype=bool)

    label_col = "newLabel" if "newLabel" in meta.columns else "Label"
    attack_mask = meta[label_col] != "Normal" if label_col == "newLabel" else meta[label_col] == "Attack"
    benign_mask = ~attack_mask

    fires[attack_mask.values] = rng.random(attack_mask.sum()) < detection_rate
    fires[benign_mask.values] = rng.random(benign_mask.sum()) < fp_rate

    alerts = meta.loc[fires, ["Destination Port", "Protocol"]].copy()
    alerts["sid"] = 1000000
    alerts["msg"] = "SIMULATED Snort alert"
    return alerts.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", help="Real alert_json.txt / eve.json path")
    ap.add_argument("--simulate", dest="sim_meta", help="meta CSV to simulate alerts against")
    ap.add_argument("--out", default="data/snort_alerts.csv")
    args = ap.parse_args()

    if args.in_path:
        alerts = parse_snort_json(args.in_path)
    elif args.sim_meta:
        alerts = simulate_alerts(args.sim_meta)
    else:
        raise SystemExit("Pass either --in <alert_json.txt> or --simulate <meta_test.csv>")

    alerts.to_csv(args.out, index=False)
    print(f"Wrote {len(alerts):,} alerts to {args.out}")


if __name__ == "__main__":
    main()
