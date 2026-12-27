# Intruvane: Snort 3 rules and machine learning compared

Do attack-detection rules and machine learning work better together? This project combines Snort 3 alerts with a trained model on 91,830 network connections.

![How each model performs](results/figures/model_comparison.png)

## What I found

**The model alone worked best.** Combining it carelessly with Snort made it much worse.

| Method | F1 | False alarms |
|---|---|---|
| XGBoost alone | 0.992 | 3.0% |
| Weighted mix, 30% Snort | 0.989 | 2.4% |
| Alert if either says so | 0.872 | 63.9% |
| Alert only if both say so | 0.002 | 0.1% |

The weighted mix cut false alarms slightly but missed more attacks.

## Why the mix struggled

The public dataset has no IP addresses or times. Alerts could be matched to connections only by port and protocol, so one DNS alert marks thousands of harmless DNS connections.

The live Snort run also produced only 12 alerts, all from a catch-all test rule. **The four custom rules in `rules/` never fired, so this doesn't show how well they work.**

## Limits

- The custom Snort rules are untested, for the reason above.
- Alerts and connections are matched only roughly, so the mixed scores say more about the matching than about Snort.
- All results come from one public dataset.

## Run it

Download the IDS2025 dataset by Panigrahi and Borah and save it as `data/IDS2025.xlsx`.

```bash
pip install -r requirements.txt openpyxl
```

```bash
python src/preprocess.py --in data/IDS2025.xlsx
```

```bash
python src/ml_train.py
```

```bash
python src/hybrid_fusion.py --model results/models/xgboost.joblib --alerts data/snort_alerts.csv --strategy weighted --weight 0.3 --threshold 0.5
```

`src/snort_parser.py` turns a Snort alert log into the alerts file. The tests need no data:

```bash
pytest
```

Built with AI assistance.
