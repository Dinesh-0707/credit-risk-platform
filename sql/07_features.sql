-- Final modelling table. Counts are 0 when there is no history; rates and
-- amounts stay NULL so the model can tell "no history" from "clean history".
CREATE OR REPLACE TABLE features AS
SELECT
    a.*,
    COALESCE(b.bureau_loan_count, 0)       AS bureau_loan_count,
    COALESCE(b.bureau_active_count, 0)     AS bureau_active_count,
    COALESCE(b.bureau_opened_last_year, 0) AS bureau_opened_last_year,
    b.* EXCLUDE (SK_ID_CURR, bureau_loan_count, bureau_active_count, bureau_opened_last_year),
    COALESCE(bb.bb_months_observed, 0)     AS bb_months_observed,
    bb.* EXCLUDE (SK_ID_CURR, bb_months_observed),
    COALESCE(p.prev_app_count, 0)          AS prev_app_count,
    COALESCE(p.prev_approved_count, 0)     AS prev_approved_count,
    COALESCE(p.prev_refused_count, 0)      AS prev_refused_count,
    p.* EXCLUDE (SK_ID_CURR, prev_app_count, prev_approved_count, prev_refused_count),
    COALESCE(i.inst_count, 0)              AS inst_count,
    i.* EXCLUDE (SK_ID_CURR, inst_count),
    COALESCE(pos.pos_months_observed, 0)   AS pos_months_observed,
    pos.* EXCLUDE (SK_ID_CURR, pos_months_observed),
    COALESCE(c.cc_months_observed, 0)      AS cc_months_observed,
    c.* EXCLUDE (SK_ID_CURR, cc_months_observed)
FROM app_features a
LEFT JOIN bureau_features         b   USING (SK_ID_CURR)
LEFT JOIN bureau_balance_features bb  USING (SK_ID_CURR)
LEFT JOIN previous_features       p   USING (SK_ID_CURR)
LEFT JOIN instalment_features     i   USING (SK_ID_CURR)
LEFT JOIN pos_features            pos USING (SK_ID_CURR)
LEFT JOIN card_features           c   USING (SK_ID_CURR)
ORDER BY a.SK_ID_CURR;
