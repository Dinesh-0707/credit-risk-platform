"""Group comparisons for attributes that are NOT model inputs, plus a proxy check."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .modelling import Model, cross_validate

ATTRIBUTES = ["gender", "age_band", "family_status"]


def group_report(frame, y, p, threshold, min_size, min_events):
    """One row per group. Small groups are listed but their rates are withheld."""
    y, p = np.asarray(y).astype(int), np.asarray(p)
    approved = p < threshold
    rows = []
    for attribute in ATTRIBUTES:
        values = frame[attribute].astype(str).to_numpy()
        for group in sorted(set(values)):
            m = values == group
            events = int(y[m].sum())
            row = {"attribute": attribute, "group": group, "n": int(m.sum()), "defaults": events}
            if m.sum() >= min_size and events >= min_events and m.sum() - events >= min_events:
                good, bad = m & (y == 0), m & (y == 1)
                row.update({
                    "default_rate": y[m].mean(),
                    "mean_pd": p[m].mean(),
                    "calibration_gap": p[m].mean() - y[m].mean(),
                    "roc_auc": roc_auc_score(y[m], p[m]),
                    "approval_rate": approved[m].mean(),
                    "good_declined_rate": (~approved[good]).mean(),
                    "defaulter_approved_rate": approved[bad].mean(),
                })
            rows.append(row)
    out = pd.DataFrame(rows)
    if "approval_rate" in out:
        best = out.groupby("attribute")["approval_rate"].transform("max")
        out["approval_ratio_to_highest"] = out["approval_rate"] / best
    return out


def proxy_check(X, attributes, params, seed, early_stopping_rounds):
    """Can the model inputs recover a protected attribute? AUC 0.5 means no."""
    targets = {
        "gender is F": (attributes["gender"] == "F", attributes["gender"].isin(["F", "M"])),
        "age under 30": (attributes["age_band"] == "<30", attributes["age_band"].notna()),
    }
    rows = []
    for name, (positive, keep) in targets.items():
        keep = keep.to_numpy()
        y = positive.to_numpy()[keep].astype(int)
        if min(y.sum(), len(y) - y.sum()) < 20:
            continue
        auc, _ = cross_validate(
            lambda: Model("lightgbm", X.columns, params, seed, early_stopping_rounds=early_stopping_rounds),
            X[keep], y, 3, seed,
        )
        rows.append({"attribute": name, "auc_from_model_inputs": auc})
    return pd.DataFrame(rows, columns=["attribute", "auc_from_model_inputs"])
