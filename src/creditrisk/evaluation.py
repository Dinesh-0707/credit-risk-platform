"""Discrimination, probability quality, ranking and uncertainty metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve


def ks_statistic(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metrics(y, p):
    y = np.asarray(y).astype(int)
    two_classes = 0 < y.sum() < len(y)
    return {
        "n": int(len(y)),
        "default_rate": float(y.mean()),
        "mean_pd": float(np.mean(p)),
        "roc_auc": float(roc_auc_score(y, p)) if two_classes else None,
        "pr_auc": float(average_precision_score(y, p)) if two_classes else None,
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ks": ks_statistic(y, p) if two_classes else None,
    }


def bootstrap_auc_ci(y, p, n_boot, seed):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):
            values.append(roc_auc_score(y[idx], p[idx]))
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def lift_table(y, p, bins=10):
    """Decile 1 is the riskiest."""
    order = np.argsort(-np.asarray(p), kind="stable")
    y, p = np.asarray(y)[order], np.asarray(p)[order]
    base = y.mean()
    rows, captured = [], 0
    for i, idx in enumerate(np.array_split(np.arange(len(y)), bins), start=1):
        captured += y[idx].sum()
        rows.append({
            "decile": i, "n": len(idx), "mean_pd": p[idx].mean(), "default_rate": y[idx].mean(),
            "lift": y[idx].mean() / base, "cumulative_capture": captured / y.sum(),
        })
    return pd.DataFrame(rows)


def calibration_table(y, p, bins=10):
    frame = pd.DataFrame({"y": y, "p": p})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), bins, labels=False)
    return frame.groupby("bin").agg(n=("y", "size"), mean_pd=("p", "mean"), observed=("y", "mean")).reset_index()
