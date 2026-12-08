# Validation methodology

| Step | Data used | Why |
|---|---|---|
| Choose logistic C, compare model families | cross-validation inside train | test set stays untouched |
| LightGBM early stopping | 15% slice of each training fit | never the scoring fold |
| Choose calibrator (none, Platt, isotonic) | cross-validation inside calibration set | avoids picking on test |
| Choose approval threshold | calibration set, model-expected profit | avoids picking on test |
| Report all metrics | test set | single final estimate |

Champion rule, fixed before seeing results: LightGBM only if its cross-validated ROC-AUC beats
logistic regression by at least `champion_min_auc_gain`; otherwise keep the simpler model.

## What this does not show

**Out-of-time performance.** The dataset has no application date, so no honest temporal split exists.
Row order and `SK_ID_CURR` are not documented as chronological and are not used as time.
The PSI figures compare samples, not periods. For real out-of-time testing, repeat the work on
[Home Credit - Credit Risk Model Stability](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability),
which has decision dates (different schema; not implemented here).

**Leakage tests have a boundary.** `tests/test_leakage.py` proves that rows dated on or after the
application do not change features. It cannot prove that a field stamped in the past was not
back-filled later, nor say when `ext_source_*` were computed.
