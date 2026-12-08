"""Small logistic model behind the web page's application form.

It uses only what a person can type into a form, so it is weaker than the main model. It is plain
arithmetic (clip, fill, standardise, weighted sum), which lets the browser reproduce it exactly.
Protected attributes are not inputs.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .evaluation import metrics

NUMERIC = ["credit_amount", "credit_to_income", "annuity_to_income", "annuity_to_credit", "years_employed",
           "external_score", "bureau_active_count", "bureau_debt_ratio", "cc_avg_utilisation",
           "inst_late_share", "prev_refused_share", "bureau_enquiries_year"]
CATEGORICAL = ["contract_type", "education", "owns_realty", "owns_car", "not_employed_flag"]


def form_frame(features):
    out = features.copy()
    out["years_employed"] = out["days_employed"] / 365.25
    out["external_score"] = out[["ext_source_1", "ext_source_2", "ext_source_3"]].mean(axis=1)
    for column in CATEGORICAL:
        out[column] = out[column].astype(object).where(out[column].notna(), "missing").astype(str)
    return out[NUMERIC + CATEGORICAL].astype({c: float for c in NUMERIC})


def _design(spec, frame):
    """Design matrix and, per column, the feature it belongs to."""
    columns, owners = [], []
    for name, s in spec["numeric"].items():
        raw = frame[name].to_numpy(float)
        missing = np.isnan(raw)
        value = np.clip(np.where(missing, s["median"], raw), s["low"], s["high"])
        columns += [(value - s["mean"]) / s["sd"], missing.astype(float)]
        owners += [name, name]
    for name, levels in spec["categorical"].items():
        values = frame[name].to_numpy()
        for level in levels:
            columns.append((values == level).astype(float))
            owners.append(name)
    return np.column_stack(columns), owners


def fit(frame, y, c=0.1):
    spec = {"numeric": {}, "categorical": {}}
    for name in NUMERIC:
        values = frame[name].dropna()
        low, high = (values.quantile(0.005), values.quantile(0.995)) if len(values) else (0.0, 0.0)
        median = values.median() if len(values) else 0.0
        filled = frame[name].fillna(median).clip(low, high)
        spec["numeric"][name] = {"median": float(median), "low": float(low), "high": float(high),
                                 "mean": float(filled.mean()), "sd": float(filled.std()) or 1.0}
    for name in CATEGORICAL:
        counts = frame[name].value_counts()
        spec["categorical"][name] = sorted(counts[counts >= 20].index)
    matrix, _ = _design(spec, frame)
    model = LogisticRegression(C=c, max_iter=3000).fit(matrix, y)
    spec["intercept"] = float(model.intercept_[0])
    spec["weights"] = [float(w) for w in model.coef_[0]]
    spec["background"] = [float(v) for v in matrix.mean(axis=0)]
    return spec


def predict(spec, frame):
    matrix, _ = _design(spec, frame)
    return 1 / (1 + np.exp(-(spec["intercept"] + matrix @ np.array(spec["weights"]))))


def build(features, attributes, train, test, threshold):
    """Fit on the pipeline's training rows and report honestly on its test rows."""
    labelled = features[features["sample"] == "train"].reset_index(drop=True)
    frame = form_frame(labelled)
    y = labelled["TARGET"].to_numpy().astype(int)
    spec = fit(frame.iloc[train], y[train])
    p = predict(spec, frame.iloc[test])
    m = metrics(y[test], p)
    age = labelled[["SK_ID_CURR"]].merge(attributes, on="SK_ID_CURR", how="left")["age_band"].to_numpy()[test]
    declined = {band: float((p[(age == band) & (y[test] == 0)] >= threshold).mean())
                for band in ["<30", "60+"] if ((age == band) & (y[test] == 0)).any()}
    spec["performance"] = {"rocAuc": m["roc_auc"], "brier": m["brier"], "meanPd": m["mean_pd"],
                           "defaultRate": m["default_rate"], "repaidDeclined": declined}
    # Typical values to pre-fill the form (medians of the training rows, not any one applicant).
    typical = labelled.iloc[train]
    spec["defaults"] = {"income": float(typical["income"].median()),
                        "credit_amount": float(typical["credit_amount"].median()),
                        "annuity": float(typical["annuity"].median())}
    # A made-up input (not a dataset row) lets the browser code prove it matches Python.
    check = {name: spec["numeric"][name]["median"] for name in NUMERIC}
    check.update({name: spec["categorical"][name][0] for name in CATEGORICAL})
    check_p = predict(spec, pd.DataFrame([check]))[0]
    spec["check"] = {"inputs": check, "pd": float(check_p)}
    return spec
