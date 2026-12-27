-- =============================================================================
-- Zippto Night Owl - Data Quality Audit Queries (SQLite)
-- File: sql/data_quality.sql
-- Purpose: Inspect all planted data-quality issues directly in SQL.
-- =============================================================================

-- DQ1: Total raw rows vs distinct order_ids (duplicate order rows)
SELECT
    COUNT(*) AS raw_rows,
    COUNT(DISTINCT order_id) AS distinct_order_ids,
    COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_order_rows_removed
FROM orders_raw;

-- DQ2: Raw rows with UTC timestamps ('Z' suffix)
SELECT
    source_system,
    COUNT(*) AS row_count,
    SUM(CASE WHEN created_at LIKE '%Z' THEN 1 ELSE 0 END) AS utc_rows
FROM orders_raw
GROUP BY source_system;

-- DQ3: Raw inconsistent city spellings
SELECT
    city,
    COUNT(*) AS row_count
FROM orders_raw
GROUP BY city
ORDER BY row_count DESC;

-- DQ4: Test orders in raw data
SELECT
    is_test,
    status,
    COUNT(*) AS raw_row_count,
    COUNT(DISTINCT order_id) AS distinct_order_ids
FROM orders_raw
GROUP BY is_test, status;

-- DQ5: Missing delivered_minutes by status
SELECT
    status,
    COUNT(*) AS total_rows,
    SUM(CASE WHEN delivered_minutes IS NULL THEN 1 ELSE 0 END) AS missing_delivered_minutes
FROM orders_raw
GROUP BY status;

-- DQ6: Refund rows and linkage verification
SELECT
    COUNT(*) AS refund_rows,
    ROUND(SUM(refund_amount), 2) AS total_refund_amount_inr,
    SUM(CASE WHEN o.order_id IS NULL THEN 1 ELSE 0 END) AS orphan_refunds
FROM refunds r
LEFT JOIN orders o ON r.base_order_id = o.order_id;

-- DQ7: Store-nights with zero orders (must be included in fixed store costs!)
SELECT
    city,
    COUNT(*) AS total_store_nights,
    SUM(has_zero_orders) AS zero_order_store_nights,
    ROUND(SUM(fixed_night_cost), 2) AS total_fixed_store_cost_inr,
    ROUND(SUM(CASE WHEN has_zero_orders = 1 THEN fixed_night_cost ELSE 0 END), 2) AS zero_order_cost_inr
FROM store_nights
GROUP BY city
ORDER BY city;
