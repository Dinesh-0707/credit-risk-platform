# Architecture

```mermaid
flowchart TD
    subgraph Raw["Kaggle CSVs (data/raw)"]
        A[application] 
        B[bureau + bureau_balance]
        P[previous_application]
        H[instalments, POS, card balances]
    end
    A --> SQL
    B --> SQL
    P --> SQL
    H --> SQL
    SQL["DuckDB SQL (sql/01-07)<br/>as-of filters, one row per application"] --> F[features]
    SQL --> S[audit attributes<br/>gender, age band, family status]
    F --> SPLIT{stratified split}
    SPLIT -->|60% train| M[baselines, logistic, LightGBM]
    SPLIT -->|20% calibration| C[calibrator + threshold]
    SPLIT -->|20% test| E[metrics, SHAP, policy, segments, PSI]
    M --> C --> E
    S -.audit only.-> FAIR[fairness report]
    E --> FAIR
    E --> R[RESULTS.md + CSVs]
    C --> J[model.joblib]
    J --> API[FastAPI]
    J --> UI[Streamlit dashboard]
```

| Module | Responsibility |
|---|---|
| `features.py` | run SQL, audit as-of rules, history segments |
| `modelling.py` | models and calibration |
| `evaluation.py` | metrics, lift, bootstrap |
| `explain.py` | SHAP (TreeSHAP or linear) |
| `policy.py` | threshold simulation and sensitivity |
| `fairness.py` | group report and proxy check |
| `stability.py` | PSI |
| `pipeline.py` | orchestration |
| `service.py` | shared by API and dashboard |
