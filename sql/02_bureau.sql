-- Credit Bureau history. As-of rule: only credits opened before the application
-- (DAYS_CREDIT < 0). A record updated AFTER the application carries future
-- knowledge in its status and amounts, so those columns are nulled for it.
CREATE OR REPLACE TEMP VIEW bureau_asof AS
SELECT
    SK_ID_CURR,
    SK_ID_BUREAU,
    DAYS_CREDIT,
    CREDIT_TYPE,
    CASE WHEN DAYS_CREDIT_UPDATE <= 0 THEN CREDIT_ACTIVE END          AS credit_active,
    CASE WHEN DAYS_CREDIT_UPDATE <= 0 THEN CREDIT_DAY_OVERDUE END     AS day_overdue,
    CASE WHEN DAYS_CREDIT_UPDATE <= 0 THEN AMT_CREDIT_MAX_OVERDUE END AS max_overdue,
    CASE WHEN DAYS_CREDIT_UPDATE <= 0 THEN CNT_CREDIT_PROLONG END     AS prolongations,
    CASE WHEN DAYS_CREDIT_UPDATE <= 0 THEN AMT_CREDIT_SUM END         AS credit_sum,
    CASE WHEN DAYS_CREDIT_UPDATE <= 0 THEN AMT_CREDIT_SUM_DEBT END    AS debt,
    CASE WHEN DAYS_CREDIT_UPDATE <= 0 THEN AMT_CREDIT_SUM_OVERDUE END AS overdue
FROM bureau
WHERE DAYS_CREDIT < 0;

CREATE OR REPLACE TABLE bureau_features AS
SELECT
    SK_ID_CURR,
    COUNT(*)                                           AS bureau_loan_count,
    COUNT(*) FILTER (WHERE credit_active = 'Active')   AS bureau_active_count,
    COUNT(*) FILTER (WHERE DAYS_CREDIT >= -365)        AS bureau_opened_last_year,
    COUNT(DISTINCT CREDIT_TYPE)                        AS bureau_credit_types,
    -MAX(DAYS_CREDIT)                                  AS bureau_days_since_newest,
    -MIN(DAYS_CREDIT)                                  AS bureau_history_days,
    MAX(day_overdue)                                   AS bureau_max_days_overdue,
    MAX(max_overdue)                                   AS bureau_max_amount_overdue,
    SUM(prolongations)                                 AS bureau_prolongations,
    SUM(credit_sum)                                    AS bureau_credit_total,
    SUM(debt)                                          AS bureau_debt_total,
    SUM(overdue)                                       AS bureau_overdue_total,
    SUM(debt) / NULLIF(SUM(credit_sum), 0)             AS bureau_debt_ratio
FROM bureau_asof
GROUP BY SK_ID_CURR;

-- Monthly bureau statuses, complete months before application only.
CREATE OR REPLACE TABLE bureau_balance_features AS
SELECT
    b.SK_ID_CURR,
    COUNT(*)                                                       AS bb_months_observed,
    AVG(CAST(bb.STATUS IN ('1','2','3','4','5') AS INTEGER))       AS bb_late_month_share,
    AVG(CAST(bb.STATUS IN ('1','2','3','4','5') AS INTEGER))
        FILTER (WHERE bb.MONTHS_BALANCE >= -12)                    AS bb_late_month_share_12m,
    MAX(CASE WHEN bb.STATUS IN ('1','2','3','4','5')
             THEN CAST(bb.STATUS AS INTEGER) ELSE 0 END)           AS bb_worst_status
FROM bureau_balance bb
JOIN bureau_asof b USING (SK_ID_BUREAU)
WHERE bb.MONTHS_BALANCE <= -1
GROUP BY b.SK_ID_CURR;
