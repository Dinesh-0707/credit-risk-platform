![Credit Risk Decision Lab: Calibrated default risk, explanations, fairness checks and policy simulation](docs/assets/banner.svg)

# Credit Risk Decision Lab

**Calibrated default risk, explanations, fairness checks and policy simulation**

![Python](https://img.shields.io/badge/Python-0D1B2E?style=flat-square&logo=python&logoColor=22D3EE) ![LightGBM](https://img.shields.io/badge/LightGBM-0D1B2E?style=flat-square) ![scikit-learn](https://img.shields.io/badge/scikit--learn-0D1B2E?style=flat-square&logo=scikitlearn&logoColor=22D3EE) ![Streamlit](https://img.shields.io/badge/Streamlit-0D1B2E?style=flat-square&logo=streamlit&logoColor=22D3EE) ![FastAPI](https://img.shields.io/badge/FastAPI-0D1B2E?style=flat-square&logo=fastapi&logoColor=22D3EE) ![React](https://img.shields.io/badge/React-0D1B2E?style=flat-square&logo=react&logoColor=22D3EE)

**[Live web demo](https://dinesh-0707.github.io/credit-risk-platform/)** · [Technical report](docs/technical_report.md) · [Calibration and fairness results](docs/report/RESULTS.md) · [Model card](docs/model_card.md)

> **Research and educational prototype. Not a real lending approval system.** All money figures rest on assumed loss and margin values.

| At a glance |  |
|---|---|
| **What it is** | Estimates the probability an applicant will have payment difficulties and simulates approval thresholds. |
| **Why it matters** | A threshold trades margin against credit loss, and can affect applicant groups very differently. |
| **Skills shown** | Predictive modelling, calibration, SHAP explainability, fairness analysis, policy simulation. |
| **What was achieved** | Test ROC-AUC 0.781 on 61,503 applications, with a clear finding that the model should not be used for decisions. |

## Project overview

Built on the Kaggle Home Credit data: SQL features, logistic regression and LightGBM models, calibration, explanations, group error rates and a simulator for approval thresholds, with a Streamlit dashboard, an API and a browser demo.

![Captioned walkthrough of the dashboard](docs/demo.gif)

The animation shows the local Streamlit dashboard. The explanation screen uses synthetic records; the other screens show aggregate results from the Kaggle data.

## Business problem

A lender wants to estimate the probability that an applicant will have payment difficulties,
weigh expected margin against credit loss when setting an approval threshold, and see whether the
model treats applicant groups unevenly.

**Intended users:** credit risk analysts, model validators and students studying the method.

## Objectives

- Rank applicants by default risk and check that probabilities are calibrated.
- Explain which inputs drive a score.
- Show the effect of the approval threshold under stated assumptions.
- Measure whether error rates differ across applicant groups.

## Solution and methodology

Base rate, logistic regression and LightGBM; application-only against all history features; and
LightGBM without the external scores. Metrics: ROC-AUC, PR-AUC, Brier, log loss, KS, lift by decile,
calibration plots, group error rates, PSI, expected loss and profit.

Data source, terms and download steps: [data/README.md](data/README.md). Validation approach: [docs/validation.md](docs/validation.md).

## Architecture

```mermaid
flowchart TD
  D[Application and history tables] --> S[SQL features with as-of filters]
  S --> M[Logistic and LightGBM, calibration, SHAP]
  M --> P[Policy simulator, fairness, PSI]
  P --> U[Dashboard, API and web demo]
```
Detail: [docs/architecture.md](docs/architecture.md).

## Technology stack

| Layer | Implemented with |
|---|---|
| Features | SQL, Python |
| Models | scikit-learn, LightGBM, Platt calibration |
| Explainability and fairness | SHAP, group error rates, PSI, mitigation experiments |
| Delivery | Streamlit, FastAPI, React on GitHub Pages |

## Key findings and results

One run on the Kaggle data, test set of 61,503 applications. Details and recommendation:
[technical report](docs/technical_report.md).
Full [calibration and fairness report](docs/report/RESULTS.md).

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Base rate | 0.500 | 0.081 | 0.0742 |
| Logistic regression, all features | 0.769 | 0.262 | 0.0670 |
| LightGBM, all features | 0.781 | 0.279 | 0.0660 |

No out-of-time validation. Under-30s who repaid would be declined far more often than older
applicants. **Not suitable for lending decisions.**

- The simulated threshold of 0.18 raises backtest profit by 9.6% over approving everyone, **under assumed economics**; plausible assumptions move the threshold from 0.065 to 0.40.

![Calibration](docs/report/calibration.png)

![Policy curve](docs/report/policy_curve.png)

## Business value

**Demonstrated (research):** how calibration, explanation and fairness checks change the reading of a model that ranks risk reasonably well.

**Potential application:** the workflow could support a model-review discussion. A lender would need its own economics, out-of-time validation and legal review first.

## Repository structure

| Folder | Contents |
|---|---|
| `data/` | download instructions (data itself is git-ignored) |
| `sql/` | feature transformations |
| `src/creditrisk/` | pipeline and library |
| `models/` | trained artefacts (git-ignored) |
| `api/`, `dashboard/` | FastAPI service, Streamlit app |
| `web/` | React demo for GitHub Pages ([details](web/README.md)) |
| `notebooks/` | results review |
| `tests/` | leakage, unit and end-to-end tests |
| `docs/` | architecture, data dictionary, validation, model card, report, demo script |

## Getting started

### Run it (Windows PowerShell, Python 3.12+)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pytest -q
```

Train on the real data (after following [data/README.md](data/README.md)):
```powershell
python -m creditrisk.pipeline
python -m creditrisk.supplementary
python -m creditrisk.mitigation
streamlit run dashboard/app.py
uvicorn api.main:app --reload
```

Try the interface before downloading anything, on **random synthetic records** (wiring check only):
```powershell
python tests/synthetic.py data/demo/raw
python -m creditrisk.pipeline --data-dir data/demo/raw --work-dir data/demo
$env:CREDIT_RISK_WORK_DIR = "data/demo"; streamlit run dashboard/app.py
```
Run `Remove-Item Env:CREDIT_RISK_WORK_DIR` afterwards to return to real results.

## Limitations and assumptions

1. **No out-of-time validation is possible** with this dataset (no application date). See [docs/validation.md](docs/validation.md).
2. **Profit and loss figures rest on assumptions** in `config.yaml`, not on data.
3. **Only granted loans have outcomes**, so loosening a threshold cannot be evaluated.
4. **Under-30s who repaid would be declined far more often** than older applicants.

## Possible next steps

- Validate out of time on a dated dataset.
- Confirm the reweighing mitigation on fresh data.
- Record a narrated video ([script](docs/demo_script.md)).

## Skills demonstrated

- Leakage-aware feature engineering and model comparison.
- Probability calibration and uncertainty intervals.
- Explainability and fairness analysis with honest conclusions.
- Turning a score into a simulated policy decision.

## Author

**Dinesh Navaneethan**<br>
MSc Artificial Intelligence with Business Strategy — Aston University

[Portfolio](https://dinesh-0707.github.io/portfolio/) · [LinkedIn](https://www.linkedin.com/in/dineshnavaneethan/)
