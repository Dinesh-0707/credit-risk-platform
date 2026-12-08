"""The most important tests: information from on/after the application date changes nothing."""
import shutil

import pandas as pd
import pytest

from creditrisk.config import Paths
from creditrisk.features import build_features


def build(raw, tmp_path, name):
    return build_features(Paths.build(raw, tmp_path / name))[0]


def inject(path, change):
    frame = pd.read_csv(path, dtype={"STATUS": str})
    extra = frame.head(200).copy()
    change(extra)
    pd.concat([frame, extra]).to_csv(path, index=False)


CASES = {
    "future bureau credit": ("bureau.csv", {"DAYS_CREDIT": 10, "SK_ID_BUREAU": None, "AMT_CREDIT_SUM_DEBT": 9e9}),
    "future bureau month": ("bureau_balance.csv", {"MONTHS_BALANCE": 0, "STATUS": "5"}),
    "future decision": ("previous_application.csv", {"DAYS_DECISION": 5, "NAME_CONTRACT_STATUS": "Refused"}),
    "future instalment": ("installments_payments.csv", {"DAYS_INSTALMENT": 20, "DAYS_ENTRY_PAYMENT": 90}),
    "future POS month": ("POS_CASH_balance.csv", {"MONTHS_BALANCE": 1, "SK_DPD": 999}),
    "future card month": ("credit_card_balance.csv", {"MONTHS_BALANCE": 0, "SK_DPD": 999}),
}


@pytest.mark.parametrize("case", CASES)
def test_future_rows_are_ignored(case, raw_dir, tmp_path):
    filename, values = CASES[case]
    before = build(raw_dir, tmp_path, "before")
    dirty = tmp_path / "dirty"
    shutil.copytree(raw_dir, dirty)

    def change(extra):
        for column, value in values.items():
            extra[column] = range(10**8, 10**8 + len(extra)) if value is None else value

    inject(dirty / filename, change)
    pd.testing.assert_frame_equal(before, build(dirty, tmp_path, "after"))


def test_late_payment_after_application_counts_as_unpaid(raw_dir, tmp_path):
    dirty = tmp_path / "dirty"
    shutil.copytree(raw_dir, dirty)
    pd.DataFrame([{
        "SK_ID_PREV": 1, "SK_ID_CURR": 100001, "NUM_INSTALMENT_VERSION": 1, "NUM_INSTALMENT_NUMBER": 1,
        "DAYS_INSTALMENT": -50, "DAYS_ENTRY_PAYMENT": 40, "AMT_INSTALMENT": 100.0, "AMT_PAYMENT": 100.0,
    }]).to_csv(dirty / "installments_payments.csv", index=False)
    row = build(dirty, tmp_path, "w").set_index("SK_ID_CURR").loc[100001]
    assert row["inst_paid_ratio"] == 0
    assert row["inst_max_days_late"] == 50


def test_protected_attributes_are_not_features(raw_dir, tmp_path):
    columns = {c.lower() for c in build(raw_dir, tmp_path, "w").columns}
    assert not columns & {"code_gender", "gender", "days_birth", "age_band", "age", "family_status",
                          "name_family_status", "cnt_children", "name_income_type"}
