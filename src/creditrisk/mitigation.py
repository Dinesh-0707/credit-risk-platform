"""Experiments to narrow the age gap in "repaid but declined". Run after the pipeline:

    python -m creditrisk.mitigation

Every option is compared at the same approval rate (set on the calibration set), except the
"looser threshold" reference. The comparison is exploratory: picking a winner from these test-set
figures would need fresh data to confirm it.
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import Paths, load_config
from .explain import global_importance
from .features import feature_columns
from .modelling import Calibrator, Model
from .pipeline import split_indices
from .policy import per_loan_value
from .report import md_table

YOUNG, OLD = "<30", "60+"


def reweighing_weights(group, y):
    """Kamiran and Calders: weight each (group, label) cell as if group and label were independent."""
    frame = pd.DataFrame({"g": np.asarray(group), "y": np.asarray(y)})
    p_group = frame["g"].map(frame["g"].value_counts(normalize=True))
    p_label = frame["y"].map(frame["y"].value_counts(normalize=True))
    p_joint = frame.groupby(["g", "y"])["y"].transform("size") / len(frame)
    return (p_group * p_label / p_joint).to_numpy()


def equalised_thresholds(p, y, group, approval_rate, iterations=40):
    """Per-group thresholds giving every group the same share of repayers declined,
    with that share chosen so overall approval matches `approval_rate`."""
    p, y, group = np.asarray(p), np.asarray(y), np.asarray(group)
    names = np.unique(group)
    low, high = 0.0, 1.0
    for _ in range(iterations):
        declined_share = (low + high) / 2
        limits = {g: np.quantile(p[(group == g) & (y == 0)], 1 - declined_share) for g in names}
        approved = p < pd.Series(group).map(limits).to_numpy()
        if approved.mean() > approval_rate:
            low = declined_share
        else:
            high = declined_share
    return {str(g): float(v) for g, v in limits.items()}


def _declined_gap(approved, y, group, high, low):
    repaid = y == 0
    return (~approved[repaid & (group == high)]).mean() - (~approved[repaid & (group == low)]).mean()


def evaluate(name, p, approved, y, amount, age, gender, baseline, econ, n_boot, seed):
    """One row of test-set results; intervals are paired bootstraps on the test rows."""
    value = per_loan_value(y.astype(float), amount, **econ)[1]
    profit_diff = np.where(approved, value, 0.0) - np.where(baseline, value, 0.0)
    rng = np.random.default_rng(seed)
    gaps, diffs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        gaps.append(_declined_gap(approved[idx], y[idx], age[idx], YOUNG, OLD))
        diffs.append(profit_diff[idx].sum())
    row = {"option": name, "approval_rate": approved.mean(), "roc_auc": roc_auc_score(y, p)}
    for band in [YOUNG, "30-44", "45-59", OLD]:
        row[f"declined_repayers_{band}"] = (~approved[(y == 0) & (age == band)]).mean()
    row.update({
        "age_gap": _declined_gap(approved, y, age, YOUNG, OLD),
        "age_gap_low": np.quantile(gaps, 0.025), "age_gap_high": np.quantile(gaps, 0.975),
        "gender_gap_M_minus_F": _declined_gap(approved, y, gender, "M", "F"),
        "young_pd_minus_observed": p[age == YOUNG].mean() - y[age == YOUNG].mean(),
        "defaulters_approved": approved[y == 1].mean(),
        "backtest_profit": value[approved].sum(),
        "profit_change": profit_diff.sum(),
        "profit_change_low": np.quantile(diffs, 0.025), "profit_change_high": np.quantile(diffs, 0.975),
    })
    return row


def run(config, paths, log=print):
    seed, tr = config["seed"], config["training"]
    econ = {k: config["policy"][k] for k in ("lgd", "ead", "margin")}
    features = pd.read_parquet(paths.processed / "features.parquet")
    labelled = features[features["sample"] == "train"].reset_index(drop=True)
    attributes = labelled[["SK_ID_CURR"]].merge(
        pd.read_parquet(paths.processed / "audit_attributes.parquet"), on="SK_ID_CURR", how="left")
    columns = feature_columns(features)
    y = labelled["TARGET"].to_numpy().astype(int)
    train, cal, test = split_indices(y, config)
    saved = pd.read_parquet(paths.processed / "test_scored.parquet", columns=["SK_ID_CURR"])
    if not np.array_equal(saved["SK_ID_CURR"].to_numpy(), labelled["SK_ID_CURR"].to_numpy()[test]):
        raise ValueError("Split differs from the pipeline run. Re-run the pipeline with this config.")

    age, gender = attributes["age_band"].astype(str).to_numpy(), attributes["gender"].astype(str).to_numpy()
    X_train, X_cal, X_test = labelled.iloc[train], labelled.iloc[cal], labelled.iloc[test]
    amount = np.nan_to_num(X_test["credit_amount"].to_numpy(float))
    bundle = joblib.load(paths.models / "model.joblib")  # trained by this project's pipeline
    champion, threshold = bundle["model"], bundle["threshold"]

    def lightgbm(cols, target, weight=None):
        return Model("lightgbm", cols, tr["lightgbm"], seed,
                     early_stopping_rounds=tr["early_stopping_rounds"]).fit(X_train, target, weight)

    def scores(model, calibrator=None):
        raw_cal = model.predict(X_cal)
        calibrator = calibrator or Calibrator("platt").fit(raw_cal, y[cal])
        return calibrator.transform(raw_cal), calibrator.transform(model.predict(X_test))

    p_cal, p_test = scores(champion, bundle["calibrator"])
    approval = float((p_cal < threshold).mean())
    limit = np.quantile(p_cal, approval)
    baseline = p_test < limit
    options = [("current model", p_test, baseline)]

    log("Ranking age proxies ...")
    young = (age == YOUNG).astype(int)
    proxy = lightgbm(columns, young[train])
    ranked = global_importance(proxy, X_train.sample(min(5000, len(X_train)), random_state=seed))["feature"].tolist()
    proxy_rows = [{"features_removed": 0, "age_under_30_auc": roc_auc_score(young[cal], proxy.predict(X_cal)),
                   "removed": "-"}]
    for k in (5, 10):
        log(f"Retraining without the {k} strongest age proxies ...")
        kept = [c for c in columns if c not in ranked[:k]]
        proxy_rows.append({"features_removed": k,
                           "age_under_30_auc": roc_auc_score(young[cal], lightgbm(kept, young[train]).predict(X_cal)),
                           "removed": ", ".join(ranked[:k])})
        cal_k, test_k = scores(lightgbm(kept, y[train]))
        options.append((f"remove {k} age proxies", test_k, test_k < np.quantile(cal_k, approval)))

    log("Retraining with reweighing ...")
    cal_w, test_w = scores(lightgbm(columns, y[train], reweighing_weights(age[train], y[train])))
    options.append(("reweigh by age band", test_w, test_w < np.quantile(cal_w, approval)))

    limits = equalised_thresholds(p_cal, y[cal], age[cal], approval)
    by_age = p_test < pd.Series(age[test]).map(limits).to_numpy()
    options.append(("threshold per age band", p_test, by_age))
    options.append(("looser single threshold (95% approval)", p_test, p_test < np.quantile(p_cal, 0.95)))

    log("Evaluating ...")
    table = pd.DataFrame([
        evaluate(name, p, approved, y[test], amount, age[test], gender[test], baseline, econ,
                 config["evaluation"]["bootstrap_samples"], seed)
        for name, p, approved in options])

    extra = by_age & ~baseline & (age[test] == YOUNG)
    swapped_out = baseline & ~by_age
    marginal = pd.DataFrame([
        {"group": "under-30s newly approved by per-age thresholds", "n": int(extra.sum()),
         "default_rate": y[test][extra].mean() if extra.any() else np.nan},
        {"group": "older applicants newly declined by per-age thresholds", "n": int(swapped_out.sum()),
         "default_rate": y[test][swapped_out].mean() if swapped_out.any() else np.nan},
    ])
    thresholds = pd.DataFrame({"age_band": list(limits), "threshold": list(limits.values())})

    out = {"mitigation": table, "mitigation_proxies": pd.DataFrame(proxy_rows),
           "mitigation_thresholds": thresholds, "mitigation_marginal": marginal}
    paths.results.mkdir(parents=True, exist_ok=True)
    for name, frame in out.items():
        frame.to_csv(paths.results / f"{name}.csv", index=False)
        log(f"\n## {name}\n\n{md_table(frame)}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir")
    run(load_config(), Paths.build(work_dir=parser.parse_args().work_dir))


if __name__ == "__main__":
    main()
