# Lending Decision Lab

> **Research and educational prototype. Not a real lending approval system.**

## Demo
**[Live web demo](https://dinesh-0707.github.io/credit-risk-platform/)** (React, runs in the browser).
The animation below shows the local Streamlit dashboard.

![Captioned walkthrough of the dashboard](docs/demo.gif)

The explanation screen uses synthetic records; the other screens show aggregate results from the Kaggle data.

## Business problem
A lender wants to estimate the probability that an applicant will have payment difficulties,
weigh expected margin against credit loss when setting an approval threshold, and see whether the
model treats applicant groups unevenly.

**Intended users:** credit risk analysts, model validators and students studying the method.

## Results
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

## Dataset
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk).
Source, terms, download steps and limitations: [data/README.md](data/README.md).

## Architecture
```mermaid
flowchart LR
    D[Application + history tables] --> S[SQL features, as-of filters]
    S --> M[Logistic / LightGBM + calibration + SHAP]
    M --> P[Policy simulator, fairness, PSI]
    P --> U[Dashboard and API]
```
Detail: [docs/architecture.md](docs/architecture.md).

## Run it (Windows PowerShell, Python 3.12+)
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

## What is compared
Base rate, logistic regression and LightGBM; application-only against all history features; and
LightGBM without the external scores. Metrics: ROC-AUC, PR-AUC, Brier, log loss, KS, lift by decile,
calibration plots, group error rates, PSI, expected loss and profit.

## Important caveats
1. **No out-of-time validation is possible** with this dataset (no application date). See [docs/validation.md](docs/validation.md).
2. **Profit and loss figures rest on assumptions** in `config.yaml`, not on data.
3. **Only granted loans have outcomes**, so loosening a threshold cannot be evaluated.

## Repository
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

## Possible next steps
- Validate out of time on a dated dataset.
- Confirm the reweighing mitigation on fresh data.
- Record a narrated video ([script](docs/demo_script.md)).
