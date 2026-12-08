import json

import pytest

from creditrisk import export_web
from creditrisk.policy import simulate


def test_export_is_consistent_and_json_safe(trained, small_config):
    paths = trained[1]
    data = export_web.build(small_config, paths, paths)
    json.dumps(data, allow_nan=False)
    assert all(e["name"].startswith("Synthetic") for e in data["examples"])

    # The browser's arithmetic on the totals must match the Python simulator.
    scorer = export_web.Scorer(paths)
    row = next(r for r in data["policy"] if r["t"] == 0.15)
    expected = simulate(scorer.data["pd_estimate"], scorer.data["credit_amount"], 0.15, 0.45, 1.0, 0.1)
    profit = 0.1 * (row["amount"] - row["amountPd"]) - 0.45 * row["amountPd"]
    assert profit == pytest.approx(expected["expected_profit"], abs=2000)


def test_real_records_are_never_exported_as_examples(trained, monkeypatch):
    monkeypatch.setattr(export_web.Scorer, "synthetic", property(lambda self: False))
    with pytest.raises(ValueError, match="refusing"):
        export_web.synthetic_examples(trained[1])


def test_form_model_never_uses_protected_attributes(trained, small_config):
    form = export_web.build(small_config, trained[1], trained[1])["form"]
    names = set(form["numeric"]) | set(form["categorical"])
    assert not names & {"gender", "age_band", "family_status", "days_birth"}
    assert 0 < form["check"]["pd"] < 1
    assert len(form["weights"]) == 2 * len(form["numeric"]) + sum(map(len, form["categorical"].values()))
