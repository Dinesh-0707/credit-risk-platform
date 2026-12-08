"""Run the SQL feature pipeline in DuckDB and audit what the as-of rules removed."""
import duckdb
import pandas as pd

from .config import ROOT, Paths

TABLES = {
    "bureau": "bureau.csv",
    "bureau_balance": "bureau_balance.csv",
    "previous_application": "previous_application.csv",
    "installments_payments": "installments_payments.csv",
    "pos_cash_balance": "POS_CASH_balance.csv",
    "credit_card_balance": "credit_card_balance.csv",
}

ID_COLUMNS = ["SK_ID_CURR", "sample", "TARGET"]

# (table, rule description, SQL predicate matching rows that break the as-of rule)
AUDIT_RULES = [
    ("bureau", "credit opened on/after application", "DAYS_CREDIT >= 0"),
    ("bureau", "record updated after application", "DAYS_CREDIT_UPDATE > 0"),
    ("bureau_balance", "month not complete at application", "MONTHS_BALANCE > -1"),
    ("previous_application", "decided on/after application", "DAYS_DECISION >= 0"),
    ("installments_payments", "due on/after application", "DAYS_INSTALMENT >= 0"),
    ("installments_payments", "paid on/after application", "DAYS_ENTRY_PAYMENT >= 0"),
    ("pos_cash_balance", "month not complete at application", "MONTHS_BALANCE > -1"),
    ("credit_card_balance", "month not complete at application", "MONTHS_BALANCE > -1"),
]


def _csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. See data/README.md for download steps.")
    return f"read_csv('{path.as_posix().replace(chr(39), chr(39) * 2)}', header=true, sample_size=-1)"


def register_raw(con, raw):
    train = _csv(raw / "application_train.csv")
    union = f"SELECT *, 'train' AS sample FROM {train}"
    test_path = raw / "application_test.csv"
    if test_path.exists():
        union += f" UNION ALL BY NAME SELECT *, 'unlabelled' AS sample FROM {_csv(test_path)}"
    con.execute(f"CREATE TABLE application AS {union}")
    for name, filename in TABLES.items():
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM {_csv(raw / filename)}")


def build_features(paths: Paths):
    """Return (features, audit_attributes, leakage_audit) and cache them as parquet."""
    paths.processed.mkdir(parents=True, exist_ok=True)
    db_path = paths.processed / "build.duckdb"
    db_path.unlink(missing_ok=True)
    # Capped so a laptop does not start swapping; DuckDB spills to disk beyond this.
    con = duckdb.connect(str(db_path), config={"memory_limit": "3GB"})
    try:
        register_raw(con, paths.raw)
        for script in sorted((ROOT / "sql").glob("*.sql")):
            con.execute(script.read_text(encoding="utf-8"))
        features = con.execute("SELECT * FROM features").df()
        attributes = con.execute("SELECT * FROM audit_attributes ORDER BY SK_ID_CURR").df()
        rows = []
        for table, rule, predicate in AUDIT_RULES:
            total, hit = con.execute(
                f"SELECT COUNT(*), COUNT(*) FILTER (WHERE {predicate}) FROM {table}"
            ).fetchone()
            rows.append({"table": table, "rule": rule, "rows": total, "rows_affected": hit})
    finally:
        con.close()
        db_path.unlink(missing_ok=True)

    if features["SK_ID_CURR"].duplicated().any():
        raise ValueError("Feature table is not one row per application")
    features.to_parquet(paths.processed / "features.parquet", index=False)
    attributes.to_parquet(paths.processed / "audit_attributes.parquet", index=False)
    return features, attributes, pd.DataFrame(rows)


def feature_columns(features):
    return [c for c in features.columns if c not in ID_COLUMNS]


def history_segment(features):
    """How much credit history existed at application time."""
    n = features["bureau_loan_count"] + features["prev_approved_count"]
    return pd.cut(n, [-1, 0, 2, float("inf")], labels=["none", "limited (1-2)", "established (3+)"]).astype(str)
