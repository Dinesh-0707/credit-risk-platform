"""Baselines, logistic regression, LightGBM and probability calibration."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

EPS = 1e-6


class Clipper(BaseEstimator, TransformerMixin):
    """Winsorise to training quantiles so extreme ratios do not dominate a linear model."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nan_to_num(np.nanquantile(X, 0.005, axis=0), nan=0.0)
        self.high_ = np.nan_to_num(np.nanquantile(X, 0.995, axis=0), nan=0.0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, names=None):
        return np.asarray(names, dtype=object)


class Model:
    """Common wrapper: fixed column order, fixed category levels, PD output."""

    def __init__(self, kind, features, params=None, seed=42, c=0.1, early_stopping_rounds=100):
        self.kind, self.features, self.seed, self.c = kind, list(features), seed, c
        self.params = params or {}
        self.early_stopping_rounds = early_stopping_rounds

    def _prepare(self, X):
        X = X[self.features].copy()
        for col in self.features:
            if col in self.categories:
                values = X[col].astype(object).where(X[col].notna(), "missing")
                if self.kind == "lightgbm":
                    X[col] = pd.Categorical(values, categories=self.categories[col])
                else:
                    X[col] = values.astype(str)
            else:
                X[col] = X[col].astype(float)
        return X

    def fit(self, X, y, sample_weight=None):
        """`sample_weight` is supported for LightGBM only."""
        if sample_weight is not None and self.kind != "lightgbm":
            raise ValueError("sample_weight is only supported for LightGBM")
        y = np.asarray(y).astype(int)
        self.categories = {
            col: sorted(set(X[col].dropna().astype(str)) | {"missing"})
            for col in self.features
            if not pd.api.types.is_numeric_dtype(X[col])
        }
        if self.kind == "prior":
            self.prior_ = float(y.mean())
            return self
        Z = self._prepare(X)
        if self.kind == "logistic":
            cats = list(self.categories)
            nums = [c for c in self.features if c not in cats]
            numeric = Pipeline([
                ("clip", Clipper()),
                ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                ("scale", StandardScaler()),
            ])
            self.pre = ColumnTransformer([
                ("num", numeric, nums),
                ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), cats),
            ])
            matrix = self.pre.fit_transform(Z)
            # No class weighting: it would distort the predicted probabilities.
            self.est = LogisticRegression(C=self.c, max_iter=2000).fit(matrix, y)
            self.background_ = matrix.mean(axis=0)
        else:
            # Early stopping uses a slice of the training data only, never calibration or test.
            w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
            Xf, Xv, yf, yv, wf, wv = train_test_split(Z, y, w, test_size=0.15, stratify=y, random_state=self.seed)
            self.est = lgb.LGBMClassifier(
                **self.params, random_state=self.seed, deterministic=True, force_col_wise=True, verbosity=-1
            )
            self.est.fit(
                Xf, yf, sample_weight=wf, eval_X=Xv, eval_y=yv, eval_sample_weight=[wv],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
            )
        return self

    def predict(self, X):
        if self.kind == "prior":
            return np.full(len(X), self.prior_)
        Z = self._prepare(X)
        if self.kind == "logistic":
            Z = self.pre.transform(Z)
        return self.est.predict_proba(Z)[:, 1]


def cross_validate(make_model, X, y, folds, seed):
    scores = []
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for fit_idx, val_idx in splitter.split(X, y):
        model = make_model().fit(X.iloc[fit_idx], y[fit_idx])
        scores.append(roc_auc_score(y[val_idx], model.predict(X.iloc[val_idx])))
    return float(np.mean(scores)), float(np.std(scores))


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


class Calibrator:
    def __init__(self, method):
        self.method = method

    def fit(self, p, y):
        if self.method == "platt":
            self.model = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p), y)
        elif self.method == "isotonic":
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        return self

    def transform(self, p):
        p = np.asarray(p, dtype=float)
        if self.method == "platt":
            p = self.model.predict_proba(_logit(p))[:, 1]
        elif self.method == "isotonic":
            p = self.model.predict(p)
        return np.clip(p, EPS, 1 - EPS)


def choose_calibrator(p, y, seed, folds=5):
    """Pick none / Platt / isotonic by cross-validated log loss inside the calibration set."""
    y = np.asarray(y).astype(int)
    scores = {}
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for method in ("none", "platt", "isotonic"):
        losses = [
            log_loss(y[v], Calibrator(method).fit(p[f], y[f]).transform(p[v]), labels=[0, 1])
            for f, v in splitter.split(p.reshape(-1, 1), y)
        ]
        scores[method] = float(np.mean(losses))
    best = min(scores, key=scores.get)
    return Calibrator(best).fit(p, y), scores
