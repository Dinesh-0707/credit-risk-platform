import numpy as np
import pytest

from creditrisk import evaluation, policy, stability
from creditrisk.config import load_config
from creditrisk.pipeline import split_indices


def test_policy_arithmetic():
    out = policy.simulate([0.1, 0.5], [100, 100], threshold=0.2, lgd=0.5, ead=1.0, margin=0.1, y=[0, 1])
    assert out["approval_rate"] == 0.5
    assert out["expected_loss"] == pytest.approx(5.0)
    assert out["expected_profit"] == pytest.approx(0.9 * 10 - 5)
    assert out["backtest_profit"] == pytest.approx(10.0)


def test_best_threshold_matches_break_even():
    p = np.linspace(0.001, 0.6, 5000)
    t = policy.best_threshold(p, np.ones_like(p), lgd=0.45, ead=1.0, margin=0.10)
    assert t == pytest.approx(policy.break_even_pd(0.45, 1.0, 0.10), abs=0.006)


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(size=20000)
    assert stability.psi(a, rng.normal(size=20000)) < 0.01
    assert stability.psi(a, rng.normal(1, 1, 20000)) > 0.25
    assert stability.psi(["a"] * 90 + ["b"] * 10, ["a"] * 50 + ["b"] * 50) > 0.25


def test_ranking_metrics_on_perfect_scores():
    y = np.array([0] * 90 + [1] * 10)
    assert evaluation.ks_statistic(y, y) == 1.0
    assert evaluation.lift_table(y, y)["lift"].iloc[0] == pytest.approx(10.0)


def test_splits_are_disjoint_and_complete():
    y = (np.arange(1000) % 10 == 0).astype(int)
    parts = split_indices(y, load_config())
    assert len(np.concatenate(parts)) == len(set(np.concatenate(parts))) == 1000
