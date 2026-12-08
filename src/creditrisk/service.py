"""Shared loading and scoring logic for the API and the dashboard."""
import joblib
import numpy as np
import pandas as pd

from . import explain, policy
from .config import Paths


class Scorer:
    def __init__(self, paths: Paths | None = None):
        paths = paths or Paths.build()
        model_path = paths.models / "model.joblib"
        if not model_path.exists():
            raise FileNotFoundError("No trained model. Run: python -m creditrisk.pipeline")
        # joblib files execute code when loaded: only load models you trained yourself.
        self.bundle = joblib.load(model_path)
        self.data = pd.read_parquet(paths.processed / "test_scored.parquet").set_index("SK_ID_CURR", drop=False)
        self.data.index.name = None
        self.results = paths.results

    @property
    def synthetic(self):
        return self.bundle["synthetic"]

    def score(self, applicant_id):
        row = self.data.loc[[applicant_id]]
        p = float(self.bundle["calibrator"].transform(self.bundle["model"].predict(row))[0])
        threshold = self.bundle["threshold"]
        return {"applicant_id": int(applicant_id), "probability_of_default": p, "threshold": threshold,
                "simulated_decision": "approve" if p < threshold else "decline"}

    def explanation(self, applicant_id, top=10):
        items = explain.explain_one(self.bundle["model"], self.data.loc[[applicant_id]], top)
        for item in items:
            if isinstance(item["value"], np.generic):
                item["value"] = item["value"].item()
        return items

    def simulate(self, threshold, lgd, ead, margin):
        return policy.simulate(self.data["pd_estimate"], self.data["credit_amount"], threshold,
                               lgd, ead, margin, y=self.data["TARGET"])
