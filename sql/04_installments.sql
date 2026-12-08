-- Repayment behaviour. Instalments due before application; only payments made
-- before application count. An instalment settled later is "unpaid" as of then.
CREATE OR REPLACE TEMP VIEW instalment_asof AS
SELECT
    SK_ID_CURR,
    SK_ID_PREV,
    NUM_INSTALMENT_VERSION,
    NUM_INSTALMENT_NUMBER,
    MAX(DAYS_INSTALMENT)                                             AS due_day,
    MAX(AMT_INSTALMENT)                                              AS amount_due,
    COALESCE(SUM(AMT_PAYMENT) FILTER (WHERE DAYS_ENTRY_PAYMENT < 0), 0) AS amount_paid,
    MAX(DAYS_ENTRY_PAYMENT) FILTER (WHERE DAYS_ENTRY_PAYMENT < 0)    AS last_paid_day
FROM installments_payments
WHERE DAYS_INSTALMENT < 0
GROUP BY SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER;

CREATE OR REPLACE TABLE instalment_features AS
WITH scored AS (
    SELECT *,
        GREATEST(
            CASE WHEN amount_paid < amount_due - 1 THEN -due_day   -- still outstanding
                 ELSE last_paid_day - due_day END,
            0) AS days_late
    FROM instalment_asof
)
SELECT
    SK_ID_CURR,
    COUNT(*)                                                   AS inst_count,
    AVG(CAST(days_late > 0 AS INTEGER))                        AS inst_late_share,
    AVG(CAST(days_late > 30 AS INTEGER))                       AS inst_late_30_share,
    AVG(CAST(days_late > 0 AS INTEGER))
        FILTER (WHERE due_day >= -365)                         AS inst_late_share_12m,
    MAX(days_late)                                             AS inst_max_days_late,
    AVG(CAST(amount_paid < amount_due - 1 AS INTEGER))         AS inst_underpaid_share,
    SUM(amount_paid) / NULLIF(SUM(amount_due), 0)              AS inst_paid_ratio
FROM scored
GROUP BY SK_ID_CURR;
