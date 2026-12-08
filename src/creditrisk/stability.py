"""Population stability index. Rule of thumb: <0.10 stable, 0.10-0.25 watch, >0.25 shifted."""
import numpy as np
import pandas as pd


def psi(expected, actual, bins=10):
    expected, actual = pd.Series(expected), pd.Series(actual)
    if pd.api.types.is_numeric_dtype(expected):
        e, a = expected.astype(float).to_numpy(), actual.astype(float).to_numpy()
        finite = e[np.isfinite(e)]
        edges = np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1))) if len(finite) else np.array([])
        inner = edges[1:-1] if len(edges) > 2 else edges[:1]

        def share(v):
            # the last bucket holds missing values
            codes = np.where(np.isfinite(v), np.searchsorted(inner, v, side="right"), len(inner) + 1)
            return np.bincount(codes, minlength=len(inner) + 2) / len(v)

        pe, pa = share(e), share(a)
    else:
        e, a = expected.astype(object).fillna("missing"), actual.astype(object).fillna("missing")
        levels = sorted(set(e) | set(a), key=str)
        pe = e.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
        pa = a.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def psi_report(reference, current, columns):
    rows = [{"feature": c, "psi": psi(reference[c], current[c])} for c in columns]
    out = pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)
    out["status"] = pd.cut(out["psi"], [-np.inf, 0.10, 0.25, np.inf], labels=["stable", "watch", "shifted"]).astype(str)
    return out
