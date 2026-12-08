# Data dictionary: engineered features

One row per application (`SK_ID_CURR`). Every history feature uses only information dated before
the application. "Empty" means null when there is no record; counts are 0.

## Application form (`sql/01_application.sql`)

| Feature | Meaning |
|---|---|
| `contract_type` | cash or revolving |
| `owns_car`, `owns_realty` | 1 if yes |
| `car_age` | years |
| `education`, `housing_type`, `occupation`, `organisation_type` | categories from the form |
| `income`, `credit_amount`, `annuity`, `goods_price` | amounts, currency not stated |
| `credit_to_income`, `annuity_to_income`, `annuity_to_credit`, `credit_to_goods` | ratios |
| `days_employed` | days in current job; empty if not employed |
| `not_employed_flag` | 1 when the raw value is the 365243 sentinel |
| `days_since_registration`, `days_since_id_change`, `days_since_phone_change` | days before application |
| `region_population`, `region_rating` | region of residence (possible proxy, see model card) |
| `ext_source_1`, `ext_source_2`, `ext_source_3` | opaque external scores |
| `bureau_enquiries_year` | credit bureau enquiries in the prior year |

## Credit bureau (`sql/02_bureau.sql`)

| Feature | Meaning |
|---|---|
| `bureau_loan_count`, `bureau_active_count`, `bureau_opened_last_year` | counts of credits |
| `bureau_credit_types` | distinct credit types |
| `bureau_days_since_newest`, `bureau_history_days` | recency and length of history |
| `bureau_max_days_overdue`, `bureau_max_amount_overdue` | worst overdue |
| `bureau_prolongations` | number of credit extensions |
| `bureau_credit_total`, `bureau_debt_total`, `bureau_overdue_total` | summed amounts |
| `bureau_debt_ratio` | debt / credit |
| `bb_months_observed` | monthly status records |
| `bb_late_month_share`, `bb_late_month_share_12m` | share of months past due |
| `bb_worst_status` | worst delinquency bucket, 0 to 5 |

## Previous Home Credit applications (`sql/03_previous_application.sql`)

| Feature | Meaning |
|---|---|
| `prev_app_count`, `prev_approved_count`, `prev_refused_count`, `prev_refused_share` | past decisions |
| `prev_days_since_last_decision` | recency |
| `prev_granted_to_requested` | mean granted / requested |
| `prev_down_payment_share` | mean down payment / requested |
| `prev_avg_term` | mean number of instalments |

## Repayment behaviour (`sql/04_installments.sql`)

| Feature | Meaning |
|---|---|
| `inst_count` | instalments that had fallen due |
| `inst_late_share`, `inst_late_30_share`, `inst_late_share_12m` | share paid late |
| `inst_max_days_late` | worst delay known at application |
| `inst_underpaid_share` | share not fully paid by application |
| `inst_paid_ratio` | paid / due |

## Monthly balances (`sql/05_pos_cash.sql`, `sql/06_credit_card.sql`)

| Feature | Meaning |
|---|---|
| `pos_months_observed`, `pos_late_month_share`, `pos_late_month_share_12m`, `pos_max_dpd_def` | point-of-sale and cash loans |
| `cc_months_observed`, `cc_avg_utilisation`, `cc_max_utilisation` | card usage against limit |
| `cc_atm_drawing_share` | cash withdrawals / all drawings |
| `cc_payment_to_minimum` | paid / minimum due |
| `cc_late_month_share` | share of months past due |

## Deliberately excluded

| Raw field | Reason |
|---|---|
| gender, date of birth, family status, children, family size | protected or close to protected; audit only |
| income type | includes pensioner and maternity leave, direct age/sex proxies |
| social-circle default counts | observation window not documented |
| document flags and building statistics | weak interpretability; left out of this version |
| previous-application termination dates | can fall after the current application |
