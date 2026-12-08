-- Point-of-sale and cash loan monthly snapshots, complete months only.
CREATE OR REPLACE TABLE pos_features AS
SELECT
    SK_ID_CURR,
    COUNT(*)                                       AS pos_months_observed,
    AVG(CAST(SK_DPD > 0 AS INTEGER))               AS pos_late_month_share,
    MAX(SK_DPD_DEF)                                AS pos_max_dpd_def,
    AVG(CAST(SK_DPD > 0 AS INTEGER))
        FILTER (WHERE MONTHS_BALANCE >= -12)       AS pos_late_month_share_12m
FROM pos_cash_balance
WHERE MONTHS_BALANCE <= -1
GROUP BY SK_ID_CURR;
