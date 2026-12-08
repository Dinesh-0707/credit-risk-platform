-- Earlier Home Credit applications decided before this one (DAYS_DECISION < 0).
-- Termination / last-due columns are deliberately unused: they can be recorded
-- after the current application date.
CREATE OR REPLACE TABLE previous_features AS
SELECT
    SK_ID_CURR,
    COUNT(*)                                                    AS prev_app_count,
    COUNT(*) FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved')   AS prev_approved_count,
    COUNT(*) FILTER (WHERE NAME_CONTRACT_STATUS = 'Refused')    AS prev_refused_count,
    AVG(CAST(NAME_CONTRACT_STATUS = 'Refused' AS INTEGER))      AS prev_refused_share,
    -MAX(DAYS_DECISION)                                         AS prev_days_since_last_decision,
    AVG(AMT_CREDIT / NULLIF(AMT_APPLICATION, 0))                AS prev_granted_to_requested,
    AVG(AMT_DOWN_PAYMENT / NULLIF(AMT_APPLICATION, 0))          AS prev_down_payment_share,
    AVG(CNT_PAYMENT)                                            AS prev_avg_term
FROM previous_application
WHERE DAYS_DECISION < 0
GROUP BY SK_ID_CURR;
