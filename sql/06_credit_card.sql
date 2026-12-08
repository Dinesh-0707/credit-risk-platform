-- Credit card monthly snapshots, complete months only.
CREATE OR REPLACE TABLE card_features AS
SELECT
    SK_ID_CURR,
    COUNT(*)                                                          AS cc_months_observed,
    AVG(AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0))             AS cc_avg_utilisation,
    MAX(AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0))             AS cc_max_utilisation,
    SUM(AMT_DRAWINGS_ATM_CURRENT) / NULLIF(SUM(AMT_DRAWINGS_CURRENT), 0) AS cc_atm_drawing_share,
    SUM(AMT_PAYMENT_TOTAL_CURRENT) / NULLIF(SUM(AMT_INST_MIN_REGULARITY), 0) AS cc_payment_to_minimum,
    AVG(CAST(SK_DPD > 0 AS INTEGER))                                  AS cc_late_month_share
FROM credit_card_balance
WHERE MONTHS_BALANCE <= -1
GROUP BY SK_ID_CURR;
