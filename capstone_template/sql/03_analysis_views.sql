-- ============================================================================
-- 03_analysis_views.sql
-- Purpose: Create clean analytical views powering Streamlit & Quarto reports
-- ============================================================================

-- VIEW 1: Headline KPI Summary (1 row)
CREATE OR REPLACE VIEW vw_kpi_summary AS
SELECT
    COUNT(*) AS total_records
    -- TODO: Add your domain KPIs, e.g.:
    -- AVG([metric_col]) AS avg_metric,
    -- MEDIAN([metric_col]) AS median_metric
FROM clean_data;

-- VIEW 2: Ranking / Breakdown by Key Category (Top 10)
CREATE OR REPLACE VIEW vw_top_categories AS
SELECT
    -- TODO: Replace with your grouping column (e.g., State / Severity / Opening)
    [category_col] AS category,
    COUNT(*) AS record_count
FROM clean_data
GROUP BY 1
ORDER BY record_count DESC
LIMIT 10;

-- VIEW 3: Trend Over Time (Monthly or Yearly)
CREATE OR REPLACE VIEW vw_time_trend AS
SELECT
    DATE_TRUNC('month', [date_col]) AS period_month,
    COUNT(*) AS record_count
FROM clean_data
WHERE [date_col] IS NOT NULL
GROUP BY 1
ORDER BY 1;
