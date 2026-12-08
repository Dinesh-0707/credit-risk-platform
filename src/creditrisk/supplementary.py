"""Extra evidence quoted in the technical report. Run after the pipeline:

    python -m creditrisk.supplementary
"""
import argparse

import numpy as np
import pandas as pd

from .config import Paths, load_config
from .evaluation import bootstrap_auc_ci
from .features import history_segment
from .report import md_table

BEHAVIOURS = ["inst_late_share_12m", "inst_late_share", "bureau_debt_ratio", "cc_avg_utilisation",
              "prev_refused_share", "prev_granted_to_requested"]


def default_rate_by_band(train, column):
    """Observed default rate by level of one behaviour. Descriptive, not causal."""
    values = train[column]
    if (values == 0).mean() > 0.3:
        band = pd.cut(values, [-np.inf, 0, 0.1, 0.25, np.inf], labels=["0", "0-10%", "10-25%", ">25%"])
    else:
        band = pd.qcut(values, 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"], duplicates="drop")
    labels = band.astype(object).where(values.notna(), "no record")
    order = [*band.cat.categories, "no record"]
    out = train.groupby(labels)["TARGET"].agg(["size", "mean"]).reindex(order).dropna()
    return pd.DataFrame({"feature": column, "band": out.index, "n": out["size"].astype(int),
                         "default_rate": out["mean"]})


def segment_intervals(scored, n_boot, seed):
    rows = []
    for name, group in scored.groupby(history_segment(scored)):
        low, high = bootstrap_auc_ci(group["TARGET"], group["pd_estimate"], n_boot, seed)
        rows.append({"history": name, "n": len(group), "defaults": int(group["TARGET"].sum()),
                     "auc_low": low, "auc_high": high})
    return pd.DataFrame(rows)


def population_profile(features):
    """Why application_test differs from the labelled sample."""
    rows = []
    for name, frame in features.groupby("sample"):
        rows.append({"sample": name, "n": len(frame),
                     "share_without_bureau_balance": frame["bb_late_month_share"].isna().mean(),
                     "share_revolving": (frame["contract_type"] == "Revolving loans").mean(),
                     "median_annuity_to_credit": frame["annuity_to_credit"].median()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir")
    paths = Paths.build(work_dir=parser.parse_args().work_dir)
    config = load_config()
    features = pd.read_parquet(paths.processed / "features.parquet")
    scored = pd.read_parquet(paths.processed / "test_scored.parquet")
    train = features[features["sample"] == "train"]

    tables = {
        "behaviour_default_rates": pd.concat([default_rate_by_band(train, c) for c in BEHAVIOURS]),
        "segment_auc_intervals": segment_intervals(scored, config["evaluation"]["bootstrap_samples"], config["seed"]),
        "population_profile": population_profile(features),
    }
    for name, table in tables.items():
        table.to_csv(paths.results / f"{name}.csv", index=False)
        print(f"\n## {name}\n\n{md_table(table)}")


if __name__ == "__main__":
    main()
