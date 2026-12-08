"""End to end: SQL features -> baselines -> champion -> calibration -> reports.

    python -m creditrisk.pipeline
"""
import argparse
import json
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import DISCLAIMER, SYNTHETIC_WARNING, evaluation, explain, fairness, policy, report, stability
from .config import Paths, load_config
from .features import build_features, feature_columns, history_segment
from .modelling import Calibrator, Model, choose_calibrator, cross_validate

# Columns derived from the historical tables (everything else comes from the application form).
HISTORY_PREFIXES = ("bureau_loan", "bureau_active", "bureau_opened", "bureau_credit", "bureau_days",
                    "bureau_history", "bureau_max", "bureau_prolong", "bureau_debt", "bureau_overdue",
                    "bb_", "prev_", "inst_", "pos_", "cc_")


def split_indices(y, cfg):
    """Disjoint train / calibration / test positions, stratified on the target."""
    seed = cfg["seed"]
    test_share, cal_share = cfg["split"]["test"], cfg["split"]["calibration"]
    rest, test = train_test_split(np.arange(len(y)), test_size=test_share, stratify=y, random_state=seed)
    train, cal = train_test_split(rest, test_size=cal_share / (1 - test_share), stratify=y[rest], random_state=seed)
    return np.sort(train), np.sort(cal), np.sort(test)


def run(config, paths, log=print):
    seed = config["seed"]
    tr, ev, pol = config["training"], config["evaluation"], config["policy"]
    synthetic = (paths.raw / "SYNTHETIC_DATA").exists()
    if synthetic:
        log(SYNTHETIC_WARNING)
    paths.models.mkdir(parents=True, exist_ok=True)
    paths.results.mkdir(parents=True, exist_ok=True)

    log("Building features with SQL ...")
    features, attributes, audit = build_features(paths)
    labelled = features[features["sample"] == "train"].reset_index(drop=True)
    columns = feature_columns(features)
    app_columns = [c for c in columns if not c.startswith(HISTORY_PREFIXES)]
    y = labelled["TARGET"].to_numpy().astype(int)
    train, cal, test = split_indices(y, config)
    X_train, X_cal, X_test = labelled.iloc[train], labelled.iloc[cal], labelled.iloc[test]
    y_train, y_cal, y_test = y[train], y[cal], y[test]

    def maker(kind, cols, c=0.1):
        return lambda: Model(kind, cols, tr["lightgbm"], seed, c, tr["early_stopping_rounds"])

    log("Selecting logistic regularisation by cross-validation ...")
    grid = {c: cross_validate(maker("logistic", columns, c), X_train, y_train, tr["cv_folds"], seed)
            for c in tr["logistic_c_grid"]}
    best_c = max(grid, key=lambda c: grid[c][0])
    log("Cross-validating LightGBM ...")
    lgb_cv = cross_validate(maker("lightgbm", columns), X_train, y_train, tr["cv_folds"], seed)
    champion = "lightgbm" if lgb_cv[0] - grid[best_c][0] >= tr["champion_min_auc_gain"] else "logistic"

    candidates = {
        "prior (base rate)": maker("prior", columns),
        "logistic, application only": maker("logistic", app_columns, best_c),
        "logistic, all features": maker("logistic", columns, best_c),
        "lightgbm, application only": maker("lightgbm", app_columns),
        "lightgbm, all features": maker("lightgbm", columns),
        "lightgbm, without external scores": maker("lightgbm", [c for c in columns if not c.startswith("ext_source")]),
    }
    cv_scores = {"logistic, all features": grid[best_c], "lightgbm, all features": lgb_cv}
    models, comparison = {}, []
    for name, make in candidates.items():
        log(f"Training {name} ...")
        models[name] = make().fit(X_train, y_train)
        m = evaluation.metrics(y_test, models[name].predict(X_test))
        cv = cv_scores.get(name, (None, None))
        comparison.append({"model": name, "cv_auc": cv[0], "cv_auc_sd": cv[1],
                           **{k: m[k] for k in ("roc_auc", "pr_auc", "brier", "log_loss", "ks")}})

    champion_name = f"{champion}, all features"
    model = models[champion_name]
    raw_cal, raw_test = model.predict(X_cal), model.predict(X_test)
    calibrator, cal_scores = choose_calibrator(raw_cal, y_cal, seed)
    p_cal, p_test = calibrator.transform(raw_cal), calibrator.transform(raw_test)

    methods, curves = [], {}
    for method in ("none", "platt", "isotonic"):
        p = Calibrator(method).fit(raw_cal, y_cal).transform(raw_test)
        m = evaluation.metrics(y_test, p)
        methods.append({"method": method, "cv_log_loss_on_calibration": cal_scores[method],
                        **{k: m[k] for k in ("brier", "log_loss", "roc_auc", "mean_pd", "default_rate")}})
        curves[method] = evaluation.calibration_table(y_test, p)

    log("Explaining, simulating policy, checking fairness and stability ...")
    importance = explain.global_importance(model, X_test.sample(min(5000, len(X_test)), random_state=seed))

    amount_cal, amount_test = X_cal["credit_amount"].to_numpy(), X_test["credit_amount"].to_numpy()
    econ = {k: pol[k] for k in ("lgd", "ead", "margin")}
    threshold = policy.best_threshold(p_cal, amount_cal, **econ)
    policy_curve = policy.curve(p_test, amount_test, y=y_test, **econ)
    points = [("approve everyone", 1.01), ("chosen", threshold),
              ("stricter (x0.5)", threshold * 0.5), ("looser (x1.5)", threshold * 1.5)]
    policy_points = pd.DataFrame(
        [{"policy": n, **policy.simulate(p_test, amount_test, t, y=y_test, **econ)} for n, t in points])
    uplift, uplift_ci = policy.uplift_ci(p_test, amount_test, y_test, threshold,
                                         n_boot=ev["bootstrap_samples"], seed=seed, **econ)
    sens = policy.sensitivity(p_cal, amount_cal, p_test, amount_test, y_test,
                              pol["sensitivity_lgd"], pol["sensitivity_margin"], pol["ead"])

    segment = history_segment(X_test).to_numpy()
    segments = []
    for name in ["none", "limited (1-2)", "established (3+)"]:
        mask = segment == name
        if mask.sum() >= ev["min_group_size"]:
            m = evaluation.metrics(y_test[mask], p_test[mask])
            segments.append({"history": name, **m, "approval_rate": float((p_test[mask] < threshold).mean())})
        else:
            segments.append({"history": name, "n": int(mask.sum())})

    test_attributes = X_test[["SK_ID_CURR"]].merge(attributes, on="SK_ID_CURR", how="left")
    fair = fairness.group_report(test_attributes, y_test, p_test, threshold,
                                 ev["min_group_size"], ev["min_group_events"])
    proxy_rows = X_train.sample(min(40000, len(X_train)), random_state=seed)
    proxy = fairness.proxy_check(
        proxy_rows[columns], proxy_rows[["SK_ID_CURR"]].merge(attributes, on="SK_ID_CURR", how="left"),
        tr["lightgbm"], seed, tr["early_stopping_rounds"])

    p_train = calibrator.transform(model.predict(X_train))
    tables = {
        "model_comparison": pd.DataFrame(comparison), "calibration_methods": pd.DataFrame(methods),
        "lift": evaluation.lift_table(y_test, p_test), "importance": importance,
        "segments": pd.DataFrame(segments), "policy_points": policy_points, "policy_curve": policy_curve,
        "sensitivity": sens, "fairness": fair, "proxy": proxy, "leakage_audit": audit,
    }
    summary = {
        "synthetic": synthetic,
        "rows": {"train": len(train), "calibration": len(cal), "test": len(test)},
        "champion": champion_name, "logistic_c": best_c, "calibration_method": calibrator.method,
        "test_metrics": evaluation.metrics(y_test, p_test),
        "auc_ci95": evaluation.bootstrap_auc_ci(y_test, p_test, ev["bootstrap_samples"], seed),
        "policy": {**econ, "threshold": threshold, "break_even_pd": policy.break_even_pd(**econ),
                   "test": policy.simulate(p_test, amount_test, threshold, y=y_test, **econ),
                   "uplift": uplift, "uplift_ci95": uplift_ci},
        "psi_score_train_test": stability.psi(p_train, p_test),
        "environment": {"python": platform.python_version()},
        "disclaimer": DISCLAIMER,
    }
    unlabelled = features[features["sample"] == "unlabelled"]
    if len(unlabelled):
        summary["psi_score_unlabelled"] = stability.psi(p_train, calibrator.transform(model.predict(unlabelled)))
        tables["psi_unlabelled"] = stability.psi_report(X_train, unlabelled, columns)

    for name, table in tables.items():
        table.to_csv(paths.results / f"{name}.csv", index=False)
    (paths.results / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report.plots(paths.results, curves, policy_curve, threshold, importance, synthetic)
    report.write_results(paths.results, summary, tables, synthetic)

    joblib.dump({"model": model, "calibrator": calibrator, "threshold": threshold, "synthetic": synthetic},
                paths.models / "model.joblib")
    X_test.assign(pd_estimate=p_test).to_parquet(paths.processed / "test_scored.parquet", index=False)
    log(f"Done. Report: {paths.results / 'RESULTS.md'}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--data-dir", help="folder with the Kaggle CSVs (default data/raw)")
    parser.add_argument("--work-dir", help="write processed data, model and results under this folder")
    args = parser.parse_args()
    paths = Paths.build(args.data_dir, args.work_dir)
    if (paths.raw / "SYNTHETIC_DATA").exists() and not args.work_dir:
        parser.error("synthetic data needs --work-dir, so it can never overwrite real results")
    run(load_config(args.config), paths)


if __name__ == "__main__":
    main()
