"""Random records in the Home Credit schema, for tests and smoke runs ONLY.

    python tests/synthetic.py data/demo/raw
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def generate(out_dir, n=3000, n_unlabelled=500, seed=0):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "SYNTHETIC_DATA").write_text("Randomly generated. Not real applicants.\n", encoding="utf-8")

    total = n + n_unlabelled
    ids = np.arange(100001, 100001 + total)
    risk = rng.normal(size=total)  # hidden driver, so models have something to find

    def pick(values, size=total):
        return rng.choice(values, size)

    def money(low, high, size=total):
        return rng.uniform(low, high, size).round(2)

    app = pd.DataFrame({
        "SK_ID_CURR": ids,
        "TARGET": (rng.random(total) < 1 / (1 + np.exp(-(1.4 * risk - 2.4)))).astype(int),
        "NAME_CONTRACT_TYPE": pick(["Cash loans", "Revolving loans"]),
        "CODE_GENDER": pick(["F", "M"]),
        "FLAG_OWN_CAR": pick(["Y", "N"]), "FLAG_OWN_REALTY": pick(["Y", "N"]),
        "OWN_CAR_AGE": pick([np.nan, 2, 8, 15]),
        "NAME_EDUCATION_TYPE": pick(["Higher education", "Secondary / secondary special"]),
        "NAME_HOUSING_TYPE": pick(["House / apartment", "With parents", "Rented apartment"]),
        "NAME_FAMILY_STATUS": pick(["Married", "Single / not married", "Widow"]),
        "OCCUPATION_TYPE": pick(["Laborers", "Core staff", "Managers", None]),
        "ORGANIZATION_TYPE": pick(["School", "Trade: type 7", "Self-employed", "XNA"]),
        "AMT_INCOME_TOTAL": money(5e4, 4e5), "AMT_CREDIT": money(5e4, 1e6),
        "AMT_ANNUITY": money(5e3, 6e4), "AMT_GOODS_PRICE": money(5e4, 9e5),
        "DAYS_BIRTH": rng.integers(-25000, -7600, total),
        "DAYS_EMPLOYED": np.where(rng.random(total) < 0.15, 365243, rng.integers(-8000, -30, total)),
        "DAYS_REGISTRATION": rng.integers(-15000, -10, total),
        "DAYS_ID_PUBLISH": rng.integers(-5000, -10, total),
        "DAYS_LAST_PHONE_CHANGE": rng.integers(-3000, 0, total),
        "REGION_POPULATION_RELATIVE": rng.uniform(0.001, 0.07, total),
        "REGION_RATING_CLIENT": pick([1, 2, 3]),
        "EXT_SOURCE_1": np.where(rng.random(total) < 0.5, np.nan, 1 / (1 + np.exp(risk + rng.normal(0, 1, total)))),
        "EXT_SOURCE_2": 1 / (1 + np.exp(risk + rng.normal(0, 1, total))),
        "EXT_SOURCE_3": 1 / (1 + np.exp(risk + rng.normal(0, 1.5, total))),
        "AMT_REQ_CREDIT_BUREAU_YEAR": pick([0, 1, 2, 3, np.nan]),
    })
    app.iloc[:n].to_csv(out / "application_train.csv", index=False)
    app.iloc[n:].drop(columns="TARGET").to_csv(out / "application_test.csv", index=False)

    def children(mean):
        counts = rng.poisson(mean, total)
        counts[rng.random(total) < 0.15] = 0  # some applicants have no history
        return np.repeat(ids, counts), np.repeat(risk, counts)

    cur, _ = children(3)
    m = len(cur)
    bureau = pd.DataFrame({
        "SK_ID_CURR": cur, "SK_ID_BUREAU": np.arange(1, m + 1),
        "CREDIT_ACTIVE": pick(["Active", "Closed"], m), "CREDIT_TYPE": pick(["Consumer credit", "Credit card"], m),
        "DAYS_CREDIT": rng.integers(-2900, -1, m), "DAYS_CREDIT_UPDATE": rng.integers(-1000, 30, m),
        "CREDIT_DAY_OVERDUE": pick([0, 0, 0, 30], m), "AMT_CREDIT_MAX_OVERDUE": money(0, 5e3, m),
        "CNT_CREDIT_PROLONG": pick([0, 0, 1], m), "AMT_CREDIT_SUM": money(1e4, 5e5, m),
        "AMT_CREDIT_SUM_DEBT": money(0, 2e5, m), "AMT_CREDIT_SUM_OVERDUE": money(0, 1e3, m),
    })
    bureau.to_csv(out / "bureau.csv", index=False)
    k = m * 6
    pd.DataFrame({
        "SK_ID_BUREAU": np.repeat(bureau["SK_ID_BUREAU"].to_numpy(), 6),
        "MONTHS_BALANCE": np.tile(np.arange(-5, 1), m), "STATUS": pick(["0", "0", "0", "C", "X", "1", "2"], k),
    }).to_csv(out / "bureau_balance.csv", index=False)

    cur, r = children(2)
    m = len(cur)
    prev_ids = np.arange(1, m + 1)
    pd.DataFrame({
        "SK_ID_PREV": prev_ids, "SK_ID_CURR": cur,
        "AMT_APPLICATION": money(1e4, 5e5, m), "AMT_CREDIT": money(1e4, 5e5, m),
        "AMT_ANNUITY": money(1e3, 3e4, m), "AMT_DOWN_PAYMENT": money(0, 1e4, m),
        "NAME_CONTRACT_STATUS": pick(["Approved", "Approved", "Refused", "Canceled"], m),
        "DAYS_DECISION": rng.integers(-2900, -1, m), "CNT_PAYMENT": pick([6, 12, 24, 36], m),
    }).to_csv(out / "previous_application.csv", index=False)

    reps = 5
    k = m * reps
    due = rng.integers(-1500, -30, k)
    late = np.where(rng.random(k) < 1 / (1 + np.exp(-(np.repeat(r, reps) - 2))), rng.integers(1, 60, k), -rng.integers(0, 10, k))
    amount = money(1e3, 2e4, k)
    pd.DataFrame({
        "SK_ID_PREV": np.repeat(prev_ids, reps), "SK_ID_CURR": np.repeat(cur, reps),
        "NUM_INSTALMENT_VERSION": 1, "NUM_INSTALMENT_NUMBER": np.tile(np.arange(1, reps + 1), m),
        "DAYS_INSTALMENT": due, "DAYS_ENTRY_PAYMENT": due + late,
        "AMT_INSTALMENT": amount, "AMT_PAYMENT": amount,
    }).to_csv(out / "installments_payments.csv", index=False)

    base = {"SK_ID_PREV": np.repeat(prev_ids, 3), "SK_ID_CURR": np.repeat(cur, 3),
            "MONTHS_BALANCE": np.tile([-3, -2, -1], m)}
    k = m * 3
    pd.DataFrame({**base, "SK_DPD": pick([0, 0, 0, 5], k), "SK_DPD_DEF": pick([0, 0, 0, 2], k)}).to_csv(
        out / "POS_CASH_balance.csv", index=False)
    pd.DataFrame({
        **base, "AMT_BALANCE": money(0, 1e5, k), "AMT_CREDIT_LIMIT_ACTUAL": pick([0, 45000, 135000], k),
        "AMT_DRAWINGS_ATM_CURRENT": money(0, 5e3, k), "AMT_DRAWINGS_CURRENT": money(0, 1e4, k),
        "AMT_PAYMENT_TOTAL_CURRENT": money(0, 1e4, k), "AMT_INST_MIN_REGULARITY": money(0, 5e3, k),
        "SK_DPD": pick([0, 0, 0, 5], k),
    }).to_csv(out / "credit_card_balance.csv", index=False)
    return out


if __name__ == "__main__":
    generate(sys.argv[1])
    print(f"Synthetic test data written to {sys.argv[1]}")
