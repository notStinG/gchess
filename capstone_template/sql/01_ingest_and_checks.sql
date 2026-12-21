-- ============================================================================
-- 01_ingest_and_checks.sql
-- Purpose: Ingest raw Kaggle dataset(s) into DuckDB & run baseline health checks
-- Rule: Save raw files inside data/raw/capstone/ (never commit raw CSVs to Git)
-- ============================================================================

-- 1. LOAD RAW DATA (Update filename to match your Kaggle download)
CREATE OR REPLACE TABLE raw_data AS
SELECT *
FROM read_csv_auto('data/raw/capstone/[your_kaggle_file].csv', ignore_errors = false);

-- Optional: Load secondary lookup/reference table if used
-- CREATE OR REPLACE TABLE raw_lookup AS
-- SELECT * FROM read_csv_auto('data/raw/capstone/[lookup_file].csv');

-- 2. ROW COUNT CHECK
SELECT 'raw_data' AS table_name, COUNT(*) AS row_count FROM raw_data;

-- 3. INSPECT COLUMNS & DATA TYPES
DESCRIBE raw_data;

-- 4. SAMPLE ROWS
SELECT * FROM raw_data LIMIT 10;

-- 5. NULL CHECK ON KEY COLUMNS (Replace column names with your key fields)
SELECT
    COUNT(*) AS total_rows,
    -- SUM(CASE WHEN [key_col_1] IS NULL THEN 1 ELSE 0 END) AS null_key_1,
    -- SUM(CASE WHEN [date_col] IS NULL THEN 1 ELSE 0 END) AS null_date,
    -- SUM(CASE WHEN [metric_col] IS NULL THEN 1 ELSE 0 END) AS null_metric
FROM raw_data;
