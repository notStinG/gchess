-- ============================================================================
-- 02_clean_and_join.sql
-- Purpose: Deduplicate, cast types, standardize strings, and join tables
-- ============================================================================

-- 1. DEDUPLICATE & CLEAN TYPES
CREATE OR REPLACE TABLE clean_data AS
WITH ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY [unique_id_or_composite_key]
            ORDER BY [timestamp_or_date_col] DESC
        ) AS rn
    FROM raw_data
    WHERE [unique_id_or_composite_key] IS NOT NULL
)
SELECT
    -- Replace with your cleaned & cast columns:
    -- CAST([date_col] AS DATE) AS event_date,
    -- UPPER(TRIM([category_col])) AS category_clean,
    -- COALESCE([numeric_col], 0) AS metric_value,
    * EXCLUDE (rn)
FROM ranked
WHERE rn = 1;

-- 2. ENRICH WITH LOOKUP TABLE (Uncomment if joining a second table)
-- CREATE OR REPLACE TABLE enriched_data AS
-- SELECT c.*, l.[lookup_attribute]
-- FROM clean_data c
-- LEFT JOIN raw_lookup l
--     ON UPPER(TRIM(c.[join_key])) = UPPER(TRIM(l.[join_key]));

-- 3. VERIFY CLEANING (Compare raw vs. clean counts)
SELECT
    (SELECT COUNT(*) FROM raw_data) AS raw_rows,
    (SELECT COUNT(*) FROM clean_data) AS clean_rows;

-- 4. EXPORT CLEAN PARQUET FOR FAST STREAMLIT & QUARTO LOADING
COPY clean_data TO 'data/processed/capstone_clean.parquet' (FORMAT PARQUET);
