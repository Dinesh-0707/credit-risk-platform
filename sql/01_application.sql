-- One row per application. Protected attributes are written to a separate audit
-- table and never reach the model feature set.
CREATE OR REPLACE TABLE app_features AS
SELECT
    SK_ID_CURR,
    sample,
    TARGET,
    NAME_CONTRACT_TYPE            AS contract_type,
    CAST(FLAG_OWN_CAR = 'Y' AS INTEGER)    AS owns_car,
    CAST(FLAG_OWN_REALTY = 'Y' AS INTEGER) AS owns_realty,
    OWN_CAR_AGE                   AS car_age,
    NAME_EDUCATION_TYPE           AS education,
    NAME_HOUSING_TYPE             AS housing_type,
    OCCUPATION_TYPE               AS occupation,
    ORGANIZATION_TYPE             AS organisation_type,
    AMT_INCOME_TOTAL              AS income,
    AMT_CREDIT                    AS credit_amount,
    AMT_ANNUITY                   AS annuity,
    AMT_GOODS_PRICE               AS goods_price,
    AMT_CREDIT  / NULLIF(AMT_INCOME_TOTAL, 0) AS credit_to_income,
    AMT_ANNUITY / NULLIF(AMT_INCOME_TOTAL, 0) AS annuity_to_income,
    AMT_ANNUITY / NULLIF(AMT_CREDIT, 0)       AS annuity_to_credit,
    AMT_CREDIT  / NULLIF(AMT_GOODS_PRICE, 0)  AS credit_to_goods,
    -- 365243 is a sentinel for "not employed", not a real duration
    -NULLIF(DAYS_EMPLOYED, 365243)            AS days_employed,
    CAST(DAYS_EMPLOYED = 365243 AS INTEGER)   AS not_employed_flag,
    -DAYS_REGISTRATION            AS days_since_registration,
    -DAYS_ID_PUBLISH              AS days_since_id_change,
    -DAYS_LAST_PHONE_CHANGE       AS days_since_phone_change,
    REGION_POPULATION_RELATIVE    AS region_population,
    REGION_RATING_CLIENT          AS region_rating,
    EXT_SOURCE_1                  AS ext_source_1,
    EXT_SOURCE_2                  AS ext_source_2,
    EXT_SOURCE_3                  AS ext_source_3,
    AMT_REQ_CREDIT_BUREAU_YEAR    AS bureau_enquiries_year
FROM application;

CREATE OR REPLACE TABLE audit_attributes AS
SELECT
    SK_ID_CURR,
    CODE_GENDER AS gender,
    CASE WHEN -DAYS_BIRTH / 365.25 < 30 THEN '<30'
         WHEN -DAYS_BIRTH / 365.25 < 45 THEN '30-44'
         WHEN -DAYS_BIRTH / 365.25 < 60 THEN '45-59'
         ELSE '60+' END AS age_band,
    NAME_FAMILY_STATUS AS family_status
FROM application;
