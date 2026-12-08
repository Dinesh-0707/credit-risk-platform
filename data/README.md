# Data

**Source:** [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (Kaggle competition, provided by Home Credit Group).

**Licence and terms:** the data is governed by the competition's rules, not by an open data licence.
Read them on the Rules tab before downloading, including what use they allow and the limits on
sharing. This repository does not contain or redistribute any of it, and `data/raw/` is git-ignored.

## Download

1. Sign in to Kaggle, open the competition page and accept its rules.
2. Either download the zip from the Data tab, or use the Kaggle CLI with your own API token:

```
kaggle competitions download -c home-credit-default-risk -p data/raw
```

3. Unzip so these files sit directly in `data/raw/`:

`application_train.csv`, `application_test.csv`, `bureau.csv`, `bureau_balance.csv`,
`previous_application.csv`, `POS_CASH_balance.csv`, `credit_card_balance.csv`,
`installments_payments.csv`

Column meanings for the raw tables are in `HomeCredit_columns_description.csv` from the same download.

## Limitations

- No application date: all dates are days or months **relative to each application**.
- Only granted loans have outcomes. Refused applicants are unseen (selection bias).
- `TARGET` marks early payment difficulties, not a charged-off loss.
- No recovery, pricing or funding cost data.
- Anonymised, one lender, undisclosed markets and period. Currency is not stated.
- `EXT_SOURCE_1/2/3` are external scores of unknown construction and timing.
