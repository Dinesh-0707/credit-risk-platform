import numpy as np
import pytest

from creditrisk.mitigation import equalised_thresholds, reweighing_weights, run


def test_reweighing_makes_group_and_label_independent():
    group = np.array(["a"] * 100 + ["b"] * 300)
    y = np.array([1] * 40 + [0] * 60 + [1] * 30 + [0] * 270)
    w = reweighing_weights(group, y)
    rates = [np.average(y[group == g], weights=w[group == g]) for g in "ab"]
    assert rates[0] == pytest.approx(rates[1]) == pytest.approx(y.mean())


def test_equalised_thresholds_match_declines_and_approval():
    rng = np.random.default_rng(0)
    group = rng.choice(["a", "b"], 40000)
    p = rng.beta(2, np.where(group == "a", 8, 20))
    y = (rng.random(len(p)) < p).astype(int)
    limits = equalised_thresholds(p, y, group, approval_rate=0.85)
    approved = p < np.where(group == "a", limits["a"], limits["b"])
    declined = [(~approved[(group == g) & (y == 0)]).mean() for g in "ab"]
    assert approved.mean() == pytest.approx(0.85, abs=0.005)
    assert declined[0] == pytest.approx(declined[1], abs=0.005)


def test_experiments_run_on_synthetic_data(trained, small_config):
    out = run(small_config, trained[1], log=lambda *_: None)
    assert len(out["mitigation"]) == 6
    assert out["mitigation"]["profit_change"].iloc[0] == 0
