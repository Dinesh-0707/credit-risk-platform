"""Write the data file for the static React demo in web/.

    python tests/synthetic.py data/demo/raw
    python -m creditrisk.pipeline --data-dir data/demo/raw --work-dir data/demo
    python -m creditrisk.export_web --synthetic-work-dir data/demo

The public page gets aggregates only. Per-applicant examples must come from a model and records
that are synthetic; anything else is refused.
"""
import argparse
import json

import numpy as np
import pandas as pd

from . import form_model
from .config import ROOT, Paths, load_config
from .evaluation import calibration_table
from .pipeline import split_indices
from .service import Scorer

THRESHOLDS = [round(t / 100, 2) for t in range(1, 41)]


def records(frame):
    """DataFrame to JSON-safe records."""
    return json.loads(frame.to_json(orient="records", double_precision=6))


def policy_totals(scored):
    """Sums per threshold, so the browser can apply any LGD, EAD and margin itself."""
    p = scored["pd_estimate"].to_numpy()
    y = scored["TARGET"].to_numpy().astype(int)
    amount = np.nan_to_num(scored["credit_amount"].to_numpy(float))
    rows = []
    for t in [*THRESHOLDS, 1.01]:
        m = p < t
        rows.append({"t": t, "approved": int(m.sum()), "defaults": int(y[m].sum()),
                     "amount": round(float(amount[m].sum()), -3),
                     "amountPd": round(float((amount[m] * p[m]).sum()), -3),
                     "amountDefault": round(float((amount[m] * y[m]).sum()), -3)})
    return rows


def group_curves(scored, attributes, min_size, min_events):
    merged = scored[["SK_ID_CURR", "TARGET", "pd_estimate"]].merge(attributes, on="SK_ID_CURR", how="left")
    out = {}
    for attribute, order in [("age_band", ["<30", "30-44", "45-59", "60+"]), ("gender", ["F", "M"])]:
        groups = []
        for name in order:
            g = merged[merged[attribute] == name]
            events = int(g["TARGET"].sum())
            if len(g) < min_size or events < min_events:
                continue
            repaid = g.loc[g["TARGET"] == 0, "pd_estimate"].to_numpy()
            groups.append({"group": name, "n": len(g),
                           "approval": [round(float((g["pd_estimate"] < t).mean()), 4) for t in THRESHOLDS],
                           "repaidDeclined": [round(float((repaid >= t).mean()), 4) for t in THRESHOLDS]})
        out[attribute] = groups
    return out


def synthetic_examples(paths, count=6):
    scorer = Scorer(paths)
    if not scorer.synthetic:
        raise ValueError("Applicant examples must come from synthetic data; refusing to export real records.")
    ranked = scorer.data.sort_values("pd_estimate", ascending=False)["SK_ID_CURR"].to_numpy()
    positions = np.linspace(0, len(ranked) - 1, count).astype(int)
    examples = []
    for number, applicant in enumerate(ranked[positions], start=1):
        score = scorer.score(applicant)
        examples.append({
            "name": f"Synthetic applicant {number}",
            "pd": round(score["probability_of_default"], 4),
            "contributions": [{"feature": c["feature"], "value": c["value"],
                               "logOdds": round(c["contribution_log_odds"], 4)}
                              for c in scorer.explanation(applicant, top=8)],
        })
    return examples


def build(config, paths, synthetic_paths):
    summary = json.loads((paths.results / "metrics.json").read_text(encoding="utf-8"))
    scored = pd.read_parquet(paths.processed / "test_scored.parquet")
    attributes = pd.read_parquet(paths.processed / "audit_attributes.parquet")

    def table(name):
        path = paths.results / f"{name}.csv"
        return records(pd.read_csv(path)) if path.exists() else []

    ev = config["evaluation"]
    features = pd.read_parquet(paths.processed / "features.parquet")
    y = features.loc[features["sample"] == "train", "TARGET"].to_numpy().astype(int)
    train, _, test = split_indices(y, config)
    return {
        "synthetic": summary["synthetic"],
        "summary": {"testRows": summary["rows"]["test"], "champion": summary["champion"],
                    "calibration": summary["calibration_method"], "aucCi": summary["auc_ci95"],
                    "threshold": summary["policy"]["threshold"], "lgd": summary["policy"]["lgd"],
                    "ead": summary["policy"]["ead"], "margin": summary["policy"]["margin"]},
        "models": table("model_comparison"),
        "calibration": records(calibration_table(scored["TARGET"].to_numpy(), scored["pd_estimate"].to_numpy())),
        "importance": table("importance")[:15],
        "segments": table("segments"),
        "proxy": table("proxy"),
        "mitigation": table("mitigation"),
        "policy": policy_totals(scored),
        "groups": group_curves(scored, attributes, ev["min_group_size"], ev["min_group_events"]),
        "examples": synthetic_examples(synthetic_paths),
        "form": form_model.build(features, attributes, train, test, summary["policy"]["threshold"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-work-dir", required=True)
    args = parser.parse_args()
    data = build(load_config(), Paths.build(), Paths.build(work_dir=args.synthetic_work_dir))
    out = ROOT / "web" / "src" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size // 1024} KB, synthetic results: {data['synthetic']})")


if __name__ == "__main__":
    main()
