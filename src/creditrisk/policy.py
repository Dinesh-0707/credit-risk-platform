"""Lending policy: approve when PD < threshold. All money figures rest on stated assumptions."""
import numpy as np
import pandas as pd

THRESHOLDS = np.round(np.arange(0.01, 0.601, 0.005), 3)


def per_loan_value(p_default, amount, lgd, ead, margin):
    """Expected loss and expected profit for each loan if approved."""
    loss = p_default * lgd * ead * amount
    return loss, (1 - p_default) * margin * amount - loss


def simulate(p, amount, threshold, lgd, ead, margin, y=None):
    p = np.asarray(p, float)
    amount = np.nan_to_num(np.asarray(amount, float))
    approved = p < threshold
    loss, profit = per_loan_value(p, amount, lgd, ead, margin)
    out = {
        "threshold": float(threshold),
        "approval_rate": float(approved.mean()),
        "approved_amount": float(amount[approved].sum()),
        "expected_loss": float(loss[approved].sum()),
        "expected_profit": float(profit[approved].sum()),
    }
    if y is not None:
        y = np.asarray(y).astype(float)
        out["observed_default_rate_approved"] = float(y[approved].mean()) if approved.any() else None
        # Outcomes are observed; LGD, EAD and margin are still assumed.
        out["backtest_profit"] = float(per_loan_value(y[approved], amount[approved], lgd, ead, margin)[1].sum())
    return out


def curve(p, amount, lgd, ead, margin, y=None, thresholds=THRESHOLDS):
    return pd.DataFrame([simulate(p, amount, t, lgd, ead, margin, y) for t in thresholds])


def best_threshold(p, amount, lgd, ead, margin):
    table = curve(p, amount, lgd, ead, margin)
    return float(table.loc[table["expected_profit"].idxmax(), "threshold"])


def break_even_pd(lgd, ead, margin):
    return margin / (margin + lgd * ead)


def uplift_ci(p, amount, y, threshold, lgd, ead, margin, n_boot, seed):
    """Bootstrap CI of backtest profit at the threshold minus approving everyone."""
    p, y = np.asarray(p), np.asarray(y).astype(float)
    value = per_loan_value(y, np.nan_to_num(np.asarray(amount, float)), lgd, ead, margin)[1]
    diff = np.where(p < threshold, value, 0.0) - value
    rng = np.random.default_rng(seed)
    sums = [diff[rng.integers(0, len(diff), len(diff))].sum() for _ in range(n_boot)]
    return float(diff.sum()), [float(np.quantile(sums, 0.025)), float(np.quantile(sums, 0.975))]


def sensitivity(p_cal, amount_cal, p_test, amount_test, y_test, lgds, margins, ead):
    rows = []
    for lgd in lgds:
        for margin in margins:
            t = best_threshold(p_cal, amount_cal, lgd, ead, margin)
            s = simulate(p_test, amount_test, t, lgd, ead, margin, y_test)
            rows.append({"lgd": lgd, "margin": margin, "threshold": t,
                         "approval_rate": s["approval_rate"], "backtest_profit": s["backtest_profit"]})
    return pd.DataFrame(rows)
