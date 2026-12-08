# Model card

> Research and educational prototype. **Not a real lending approval system.**

**Model:** probability of early payment difficulty, regularised logistic regression or LightGBM
(chosen by the rule in [validation.md](validation.md)), then calibrated.
**Measured (test set):** LightGBM, ROC-AUC 0.781, Brier 0.0660, Platt calibration.
Under-30s who repaid are declined at 16.6% against 2.5% for 60+ at PD < 0.18.
Details: [technical_report.md](technical_report.md).

## Intended use
- Learning and demonstrating credit risk modelling, explanation and policy analysis.
- Intended readers: students, data scientists, risk analysts reviewing the method.

## Out of scope
- Approving, declining, pricing or limiting credit for any person.
- Any population, lender or period other than the dataset.
- Adverse action reasons: SHAP output is not a legally adequate explanation.

## Inputs
Application details and credit history ([data_dictionary.md](data_dictionary.md)).
Gender, age, family status, children and income type are not inputs.

## Risks and limitations
- **Selection bias:** trained only on granted loans; behaviour on refused applicants is unknown.
- **Target:** early payment difficulty, not loss. Expected-loss figures depend on assumed LGD, EAD and margin.
- **No temporal validation:** drift over time is unmeasured.
- **Proxies:** removing protected attributes does not remove their signal. Employment length,
  occupation, organisation type, region and external scores can carry it. See the proxy check.
- **Fairness:** group rates can differ in approval, error and calibration at once, and these cannot
  generally all be equalised together. The saved model applies no mitigation; experiments and their costs are in the technical report.
- **Thin files:** check the history-segment table before trusting scores for applicants with little history.
- **External scores:** unknown construction. The comparison table includes a model without them.
- **Feedback loops:** a deployed policy changes which outcomes are observed later.

## Monitoring that a real deployment would need
Score and feature PSI each period, observed vs predicted default by vintage and group, approval
rate by group, override rate, and a documented retraining and rollback trigger.

## Web form model

The application form on the web demo uses a separate, smaller logistic regression
(`src/creditrisk/form_model.py`), because a form cannot supply the full feature set.
Test ROC-AUC 0.746, Brier 0.0684. At PD 0.18 it declines
16.8% of repaying applicants under 30 and 3.0% aged 60 and over.
It relies heavily on the external score. Its approve / review / decline bands are illustrative, and
the review boundary (half the break-even risk) is an arbitrary choice, not an optimised one.
