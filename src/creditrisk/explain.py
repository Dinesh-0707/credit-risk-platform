"""SHAP values in log-odds of the uncalibrated model.

LightGBM: exact TreeSHAP through `pred_contrib`.
Logistic regression: linear SHAP, coef * (x - training mean), summed per input column.
Calibration is monotonic, so the direction of each contribution carries over to the PD.
"""
import numpy as np
import pandas as pd


def _source_column(name, model):
    kind, rest = name.split("__", 1)
    if kind == "num":
        return rest.removeprefix("missingindicator_")
    matches = [c for c in model.categories if rest.startswith(c + "_")]
    return max(matches, key=len)


def contributions(model, X):
    Z = model._prepare(X)
    if model.kind == "lightgbm":
        raw = model.est.booster_.predict(Z, pred_contrib=True, num_iteration=model.est.best_iteration_)
        return pd.DataFrame(raw[:, :-1], columns=model.features, index=X.index)
    if model.kind == "logistic":
        values = (model.pre.transform(Z) - model.background_) * model.est.coef_[0]
        sources = [_source_column(n, model) for n in model.pre.get_feature_names_out()]
        frame = pd.DataFrame(values, columns=sources, index=X.index)
        return frame.T.groupby(level=0, sort=False).sum().T.reindex(columns=model.features, fill_value=0.0)
    raise ValueError(f"No explanation available for model kind {model.kind!r}")


def global_importance(model, X):
    values = contributions(model, X)
    out = pd.DataFrame({"feature": values.columns, "mean_abs_shap": np.abs(values.to_numpy()).mean(axis=0)})
    return out.sort_values("mean_abs_shap", ascending=False, ignore_index=True)


def explain_one(model, row, top=10):
    """Largest contributions for a single-row frame."""
    values = contributions(model, row).iloc[0]
    order = values.abs().sort_values(ascending=False).index[:top]
    return [
        {
            "feature": f,
            "value": None if pd.isna(row.iloc[0][f]) else row.iloc[0][f],
            "contribution_log_odds": float(values[f]),
            "effect": "raises risk" if values[f] > 0 else "lowers risk",
        }
        for f in order
    ]
