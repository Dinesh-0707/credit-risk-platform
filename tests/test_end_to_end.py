"""Smoke tests on synthetic data. They check wiring, never model quality claims."""
import re
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from api.main import app, get_scorer
from creditrisk import explain
from creditrisk.config import ROOT
from creditrisk.features import feature_columns
from creditrisk.modelling import Model
from creditrisk.service import Scorer


def test_outputs_exist_and_are_labelled_synthetic(trained):
    _, paths, summary = trained
    assert summary["synthetic"]
    assert "SYNTHETIC DATA" in (paths.results / "RESULTS.md").read_text(encoding="utf-8")
    assert (paths.models / "model.joblib").exists()


def test_shap_values_add_up_to_the_model_score(trained):
    scorer = Scorer(trained[1])
    data = scorer.data.head(300)
    for kind in ("logistic", "lightgbm"):
        model = Model(kind, feature_columns(data.drop(columns="pd_estimate")),
                      {"n_estimators": 30, "min_child_samples": 5}, early_stopping_rounds=10)
        model.fit(scorer.data, scorer.data["TARGET"])
        p = model.predict(data)
        gap = np.log(p / (1 - p)) - explain.contributions(model, data).sum(axis=1).to_numpy()
        assert np.ptp(gap) < 1e-6  # differs only by the constant base value


def test_api(trained):
    scorer = Scorer(trained[1])
    app.dependency_overrides[get_scorer] = lambda: scorer
    try:
        client = TestClient(app)
        applicant = int(scorer.data.index[0])
        body = client.get(f"/applicants/{applicant}").json()
        assert 0 < body["probability_of_default"] < 1
        assert "SYNTHETIC" in body["notice"]
        assert client.get(f"/applicants/{applicant}/explanation").json()["contributions"]
        assert client.post("/simulate", json={"threshold": 0.1}).status_code == 200
        assert client.post("/simulate", json={"threshold": 2}).status_code == 422
        assert client.get("/applicants/1").status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_dashboard_renders(trained, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CREDIT_RISK_WORK_DIR", str(trained[0]))
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.title


def test_every_feature_is_in_the_data_dictionary(trained):
    documented = set(re.findall(r"`([a-z0-9_]+)`", Path(ROOT / "docs" / "data_dictionary.md").read_text(encoding="utf-8")))
    columns = feature_columns(Scorer(trained[1]).data.drop(columns="pd_estimate"))
    assert not [c for c in columns if c not in documented]
