import pytest
import re
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
PROC = BASE / "data" / "processed_v4"


def test_no_leaky_feature_names():
    """Fail if any feature name contains peak, excess, or discharge unless allow-listed as lagged."""
    import json
    spec_path = PROC / "feature_spec.json"
    if not spec_path.exists():
        pytest.skip(f"Gitignored processed feature spec is missing: {spec_path}")
    with open(spec_path) as f:
        spec = json.load(f)
    features = spec["features"]

    forbidden = ["peak", "excess", "discharge"]
    for f in features:
        f_lower = f.lower()
        for word in forbidden:
            if word in f_lower:
                # Only allowed if explicitly lagged/antecedent
                assert "lag" in f_lower or "prev" in f_lower, f"Forbidden leaky keyword '{word}' in feature: '{f}'"


def test_within_gauge_correlation():
    """
    For each feature, compute correlation with residual WITHIN each gauge (demeaned per gauge);
    fail if median absolute within-gauge correlation exceeds 0.8.
    """
    csv_path = PROC / "events_tabular_v4.csv"
    if not csv_path.exists():
        pytest.skip(f"Gitignored processed event data is missing: {csv_path}")
    df = pd.read_csv(csv_path)

    import json
    with open(PROC / "feature_spec.json") as f:
        features = json.load(f)["features"]

    # Compute demeaned residual and demeaned features within each gauge
    grouped = df.groupby("GaugeID")

    # Only evaluate gauges with at least 5 events and variance > 0
    valid_gauges = [gid for gid, group in grouped if len(group) >= 5 and group["residual"].std() > 1e-5]
    assert len(valid_gauges) >= 20, f"Expected at least 20 valid gauges for within-gauge audit, got {len(valid_gauges)}"

    leaky_features = []
    for feat in features:
        gauge_corrs = []
        for gid in valid_gauges:
            group = grouped.get_group(gid)
            feat_vals = group[feat]
            res_vals = group["residual"]
            if feat_vals.std() > 1e-6 and res_vals.std() > 1e-6:
                corr = np.corrcoef(feat_vals, res_vals)[0, 1]
                if np.isfinite(corr):
                    gauge_corrs.append(corr)

        if len(gauge_corrs) > 0:
            median_abs_corr = float(np.median(np.abs(gauge_corrs)))
            # If median absolute correlation > 0.8, flag as leakage
            if median_abs_corr > 0.8:
                leaky_features.append((feat, median_abs_corr))

    assert not leaky_features, f"Features failed within-gauge leakage test (|r| > 0.8): {leaky_features}"
