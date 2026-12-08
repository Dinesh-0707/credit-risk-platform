# Technical report

> Research and educational prototype. Not a real lending approval system.

Figures are from one run (seed 42) on the Kaggle Home Credit Default Risk data. Full tables and plots:
[report/RESULTS.md](report/RESULTS.md), a copy of the run's `docs/results/`, produced by `python -m creditrisk.pipeline` and
`python -m creditrisk.supplementary`. Money is in the dataset's unstated currency.

## Summary

- LightGBM on all features ranks risk best: test ROC-AUC **0.781** (95% CI 0.774 to 0.788),
  against 0.769 for logistic regression. The gain over the simpler model is real but small.
- Under assumed economics, a PD threshold of 0.18 raises backtest profit, but the right threshold
  moves from 0.065 to 0.40 across plausible assumptions.
- Applicants under 30 who repaid would be declined far more often than older ones.
- **Recommendation: do not adopt this for lending decisions.**

## 1. Problem and method

Estimate each applicant's probability of default, weigh margin against loss when setting an approval
threshold, and check whether outcomes differ across groups. Intended readers: credit risk analysts
and model reviewers. Method: [data_dictionary.md](data_dictionary.md), [validation.md](validation.md).
Split: 184,506 train, 61,502 calibration, 61,503 test.

## 2. How good are the probabilities?

| Model (test set) | ROC-AUC | PR-AUC | Brier | Log loss | KS |
|---|---|---|---|---|---|
| Base rate | 0.500 | 0.081 | 0.0742 | 0.2805 | 0.000 |
| Logistic, application only | 0.748 | 0.234 | 0.0683 | 0.2490 | 0.369 |
| Logistic, all features | 0.769 | 0.262 | 0.0670 | 0.2426 | 0.402 |
| LightGBM, application only | 0.762 | 0.250 | 0.0675 | 0.2448 | 0.387 |
| **LightGBM, all features** | **0.781** | **0.279** | **0.0660** | **0.2384** | **0.425** |
| LightGBM, no external scores | 0.756 | 0.240 | 0.0680 | 0.2468 | 0.376 |

- History tables add about 0.02 ROC-AUC to either model family.
- Removing the three external scores costs 0.025, more than all the history features add. The model
  depends heavily on inputs whose construction and timing are unknown.
- The riskiest tenth defaults at 30.0% (3.7 times the average) and holds 37% of defaults; the safest
  tenth defaults at 0.9%.
- Mean predicted PD is 8.0% against 8.1% observed. Platt scaling was selected, but it changes log loss
  and Brier score by almost nothing: the uncalibrated model was already well calibrated.

![Calibration](report/calibration.png)

## 3. Which behaviours go with higher risk?

Observed default rate (all labelled rows; overall about 8%). These are associations, not causes.

| Behaviour | Lowest group | Highest group |
|---|---|---|
| Instalments paid late, last 12 months | none: 6.7% | over 25%: 13.7% |
| Average card utilisation | bottom quarter: 5.4% | top quarter: 14.5% |
| Bureau debt / credit | bottom quarter: 5.5% | top quarter: 11.5% |
| Share of past applications refused | none: 7.1% | over 25%: 12.3% |

The largest SHAP contributions come from the external scores, followed by organisation type,
previous loan term, credit-to-goods ratio and recent late payment.

## 4. Limited credit histories

| History at application | n | Defaults | ROC-AUC (95% CI) | Mean PD / observed | Approved |
|---|---|---|---|---|---|
| None | 507 | 36 | 0.794 (0.725 to 0.863) | 7.9% / 7.1% | 90.7% |
| 1 to 2 records | 7,995 | 885 | 0.767 (0.749 to 0.784) | 10.3% / 11.1% | 83.8% |
| 3 or more | 53,001 | 4,044 | 0.781 (0.774 to 0.788) | 7.7% / 7.6% | 90.4% |

With only 36 defaults, the "none" group is too small to say whether the model works better or worse
there. The 1 to 2 group is riskier and slightly under-predicted.

## 5. Moving the threshold

Assumed, not measured: LGD 0.45, EAD 1.0, margin 0.10.

| Policy | Approval rate | Expected loss (m) | Backtest profit (m) |
|---|---|---|---|
| Approve all | 100% | 1,236 | 2,150 |
| PD < 0.27 | 95.3% | 991 | 2,317 |
| **PD < 0.18** | **89.5%** | **805** | **2,357** |
| PD < 0.09 | 72.6% | 478 | 2,202 |

At 0.18 backtest profit is 207m (9.6%) above approving all (95% bootstrap CI 185m to 230m). That
interval covers test-set sampling only, not uncertainty in the assumptions or the model.
The chosen threshold is essentially the analytic break-even (0.182), so it is set by the assumed
margin and LGD. Across LGD 0.30 to 0.75 and margin 0.05 to 0.20, the threshold ranges from 0.065 to
0.40 and approval from 62% to 99%.

"Approve all" means everyone in this sample, who had all already been granted credit.

![Policy curve](report/policy_curve.png)

## 6. Fairness

At PD < 0.18:

| Group | Observed default | Approved | Repaid but declined | Defaulted but approved |
|---|---|---|---|---|
| Women | 7.0% | 91.2% | 6.8% | 64.9% |
| Men | 10.2% | 86.2% | 10.6% | 57.3% |
| Under 30 | 11.3% | 79.6% | 16.6% | 49.6% |
| 30 to 44 | 8.8% | 88.4% | 8.9% | 60.1% |
| 45 to 59 | 6.9% | 92.6% | 5.5% | 67.7% |
| 60 and over | 5.0% | 96.7% | 2.5% | 81.2% |

- No group falls below 0.80 of the highest approval rate, but under-30s are close at 0.82, and a
  repaying applicant under 30 is about 6.5 times as likely to be declined as one aged 60 or over.
- Observed default rates differ between groups, which explains some of the gap but does not by itself
  justify it.
- Leaving gender and age out of the inputs does not hide them: the inputs predict gender with AUC 0.88
  and "under 30" with AUC 0.96.
- Separated applicants are under-predicted (7.5% predicted, 9.0% observed).

The saved model applies no mitigation. The experiments below measure what one would cost.

### Mitigation experiments (`python -m creditrisk.mitigation`)

All at the same 89.5% approval rate except the last row. "Gap" is the share of repayers declined,
under-30s minus 60 and over. "Ratio" divides one share by the other.

| Option | Under 30 | 60+ | Gap, points (95% CI) | Ratio | ROC-AUC | Backtest profit change (95% CI) |
|---|---|---|---|---|---|---|
| Current model | 16.6% | 2.5% | 14.0 (13.2 to 14.9) | 6.5 | 0.781 | 0 |
| Remove 5 strongest age proxies | 15.2% | 2.9% | 12.3 (11.5 to 13.1) | 5.3 | 0.775 | -19m (-31m to -5m) |
| Remove 10 strongest age proxies | 16.5% | 2.8% | 13.7 (12.8 to 14.7) | 5.9 | 0.766 | -35m (-49m to -20m) |
| Reweigh training data by age band | 13.3% | 5.4% | 7.9 (7.0 to 8.7) | 2.5 | 0.777 | -9m (-21m to +1m) |
| A threshold per age band | 7.2% | 8.1% | -0.8 (-1.6 to 0.0) | 0.9 | 0.781 | -21m (-32m to -9m) |
| One looser threshold (95% approval) | 7.0% | 0.8% | 6.2 (5.6 to 6.8) | 8.7 | 0.781 | -36m (-50m to -20m) |

- **Removing proxies does little.** After dropping ten features, "under 30" is still predicted with
  AUC 0.85 (from 0.96), and the age gap barely moves. The gender gap did fall, from 3.8 to 1.1 points.
- **Reweighing roughly halves the gap** and its profit cost is not clearly different from zero. Part
  of the narrowing comes from declining more repayers aged 60 and over, and it under-predicts default
  for under-30s by 1.0 point.
- **Per-age thresholds close the gap** (0.26 for under 30, 0.11 for 60 and over). The extra under-30s
  approved default at 20.2%, above the 18.2% break-even, while the older applicants newly declined
  default at 13.8%. It also treats people differently by age at decision time, which may be unlawful.
- **A looser threshold is not a fix:** the gap shrinks in points but the ratio gets worse.

These options were compared on the test set, so choosing one would need confirmation on fresh data.
Equalising this one error rate does not equalise the others.

## 7. Stability

- No out-of-time validation: the data has no application date.
- Score PSI against `application_test` is 0.006, but some inputs differ sharply. In `application_test`,
  13% lack bureau monthly history against 70% in training, and 0.9% of loans are revolving against
  9.5%. It is a differently composed population, so a low score PSI is not evidence of stability over time.

## 8. Policy recommendation

**Do not use this model or threshold to decide on applications.** As research, PD < 0.18 is the
best point under the stated assumptions. Before even a shadow trial:

1. Replace assumed LGD, EAD and margin with the lender's own figures and re-choose the threshold.
2. Validate on dated, out-of-time data.
3. Decide with legal and risk owners which fairness criterion applies. Reweighing is the candidate
   to examine first; confirm it on fresh data.
4. Establish how the external scores are built and when they are known.
5. Address selection bias from observing only granted loans.

## 9. Limitations

See [model_card.md](model_card.md).
