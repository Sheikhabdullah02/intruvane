import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from hybrid_fusion import correlate_alerts, evaluate, fuse
from preprocess import split_and_scale


def test_alerts_match_on_port_and_protocol():
    flows = pd.DataFrame({"Destination Port": [53, 80, 53], "Protocol": [17, 6, 6]})
    alerts = pd.DataFrame({"dst_port": [53], "protocol": ["UDP"]})
    assert correlate_alerts(flows, alerts).tolist() == [True, False, False]


def test_fusion_strategies():
    snort, model = np.array([True, True, False]), np.array([0.9, 0.2, 0.9])
    assert fuse(snort, model, "or", 0.5).tolist() == [True, True, True]
    assert fuse(snort, model, "and", 0.5).tolist() == [True, False, False]
    assert fuse(snort, model, "weighted", 0.5, 0.3).tolist() == [True, False, True]


def test_false_alarm_rate():
    assert evaluate(np.array([0, 0, 1, 1]), np.array([True, False, True, True]))["false_alarm_rate"] == 0.5


def test_split_keeps_ports_and_labels_out_of_the_features():
    rows = 100
    flows = pd.DataFrame({"Source Port": range(rows), "Destination Port": 80, "Protocol": 6,
                          "Flow Duration": np.arange(rows, dtype=float), "newLabel": ["Normal", "DoS"] * (rows // 2)})
    data = split_and_scale(flows)
    assert data["feature_cols"] == ["Flow Duration"]
    assert len(data["X_test"]) == 20 and data["y_test"].sum() == 10
