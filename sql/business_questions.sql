-- =============================================================================
-- Zippto Night Owl - All 12 Business Questions (SQLite)
-- File: sql/business_questions.sql
-- Definitions:
--   Night        = 00:00 to 04:00 IST (order_hour_ist IN (0, 1, 2, 3))
--   Since launch = created_at_ist >= '2026-09-28 00:00:00' (is_since_launch = 1)
--   Base table   = `orders` (cleaned, deduplicated, non-test, DELIVERED orders)
--   Net revenue  = 0.22 * (gmv - discount) + delivery_fee  (per cost_sheet.json)
-- =============================================================================

-- Q1: How many delivered orders are there after cleaning (all 16 weeks)?
SELECT COUNT(*) AS delivered_orders_all_16_weeks
FROM orders;

-- Q2: Net GMV (GMV minus refunds) by city since launch, ranked.
SELECT
    RANK() OVER (ORDER BY SUM(gmv - refund_amount) DESC) AS gmv_rank,
    city,
    COUNT(*) AS orders_since_launch,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(SUM(refund_amount), 2) AS total_refunds,
    ROUND(SUM(gmv - refund_amount), 2) AS net_gmv
FROM orders
WHERE is_since_launch = 1
GROUP BY city
ORDER BY net_gmv DESC;

-- Q3: Share of orders since launch that are night orders (%).
SELECT
    COUNT(*) AS total_orders_since_launch,
    SUM(is_night) AS night_orders_since_launch,
    ROUND(100.0 * SUM(is_night) / COUNT(*), 2) AS night_order_share_pct
FROM orders
WHERE is_since_launch = 1;

-- Q4: Average order value (GMV) of night orders vs day orders since launch.
SELECT
    day_night,
    COUNT(*) AS order_count,
    ROUND(AVG(gmv), 2) AS avg_order_value_gmv
FROM orders
WHERE is_since_launch = 1
GROUP BY day_night
ORDER BY day_night DESC;

-- Q5: On-time % (delivered within promised minutes) for night vs day since launch.
SELECT
    day_night,
    COUNT(*) AS order_count,
    SUM(is_on_time) AS on_time_orders,
    ROUND(100.0 * SUM(is_on_time) / COUNT(*), 2) AS on_time_pct
FROM orders
WHERE is_since_launch = 1
GROUP BY day_night
ORDER BY day_night DESC;

-- Q6: Contribution margin per order for night vs day since launch
--     (includes fixed night store cost across ALL store-nights, including zero-order nights).
WITH order_agg AS (
    SELECT
        is_night,
        day_night,
        COUNT(*) AS order_count,
        SUM(0.22 * (gmv - discount) + delivery_fee) AS net_revenue,
        SUM(rider_cost_per_order) AS total_rider_cost,
        SUM(packaging_cost) AS total_packaging_cost
    FROM orders
    WHERE is_since_launch = 1
    GROUP BY is_night, day_night
),
store_cost AS (
    SELECT SUM(fixed_night_cost) AS total_night_store_cost
    FROM store_nights
)
SELECT
    oa.day_night,
    oa.order_count,
    ROUND(oa.net_revenue, 2) AS net_revenue,
    ROUND(oa.total_rider_cost, 2) AS total_rider_cost,
    ROUND(oa.total_packaging_cost, 2) AS total_packaging_cost,
    ROUND(CASE WHEN oa.is_night = 1 THEN sc.total_night_store_cost ELSE 0.0 END, 2) AS night_store_cost,
    ROUND(
        oa.net_revenue - oa.total_rider_cost - oa.total_packaging_cost
        - CASE WHEN oa.is_night = 1 THEN sc.total_night_store_cost ELSE 0.0 END,
        2
    ) AS total_contribution_margin,
    ROUND(
        (
            oa.net_revenue - oa.total_rider_cost - oa.total_packaging_cost
            - CASE WHEN oa.is_night = 1 THEN sc.total_night_store_cost ELSE 0.0 END
        ) / oa.order_count,
        2
    ) AS contribution_margin_per_order
FROM order_agg oa
CROSS JOIN store_cost sc
ORDER BY oa.is_night DESC;

-- Q7: Which city has the most negative contribution margin per night order?
WITH city_night AS (
    SELECT
        city,
        COUNT(*) AS night_orders,
        SUM(0.22 * (gmv - discount) + delivery_fee) AS net_revenue,
        SUM(rider_cost_per_order) AS total_rider_cost,
        SUM(packaging_cost) AS total_packaging_cost
    FROM orders
    WHERE is_since_launch = 1 AND is_night = 1
    GROUP BY city
),
city_store_cost AS (
    SELECT city, SUM(fixed_night_cost) AS night_store_cost
    FROM store_nights
    GROUP BY city
)
SELECT
    cn.city,
    cn.night_orders,
    ROUND(cn.net_revenue - cn.total_rider_cost - cn.total_packaging_cost - csc.night_store_cost, 2) AS total_night_cm,
    ROUND((cn.net_revenue - cn.total_rider_cost - cn.total_packaging_cost - csc.night_store_cost) / cn.night_orders, 2) AS cm_per_night_order
FROM city_night cn
JOIN city_store_cost csc ON cn.city = csc.city
ORDER BY cm_per_night_order ASC;

-- Q8: Night repeat rate (% of customers with >=1 night order since launch who placed >=2).
WITH cust_night AS (
    SELECT
        customer_id,
        COUNT(*) AS night_order_count
    FROM orders
    WHERE is_since_launch = 1 AND is_night = 1
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS night_customers,
    SUM(CASE WHEN night_order_count >= 2 THEN 1 ELSE 0 END) AS repeat_night_customers,
    ROUND(100.0 * SUM(CASE WHEN night_order_count >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_repeat_rate_pct
FROM cust_night;

-- Q9: Refund rate (refunded GMV as % of GMV) for night vs day since launch.
SELECT
    day_night,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(SUM(refund_amount), 2) AS refunded_gmv,
    ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 2) AS refund_rate_pct
FROM orders
WHERE is_since_launch = 1
GROUP BY day_night
ORDER BY day_night DESC;

-- Q10: How many duplicate order rows were removed?
SELECT
    COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_order_rows_removed
FROM orders_raw;

-- Q11: How many raw rows have timestamps stamped in UTC?
SELECT
    COUNT(*) AS raw_utc_timestamp_rows
FROM orders_raw
WHERE created_at LIKE '%Z';

-- Q12: Experiment: night orders per assigned user (free_delivery vs control) & % lift.
WITH night_by_cust AS (
    SELECT customer_id, COUNT(*) AS n_night
    FROM orders
    WHERE is_since_launch = 1 AND is_night = 1
    GROUP BY customer_id
),
rates AS (
    SELECT
        ea.experiment_group,
        COUNT(*) AS assigned_users,
        SUM(COALESCE(nc.n_night, 0)) AS night_orders,
        1.0 * SUM(COALESCE(nc.n_night, 0)) / COUNT(*) AS night_orders_per_user
    FROM experiment_assignments ea
    LEFT JOIN night_by_cust nc ON ea.customer_id = nc.customer_id
    GROUP BY ea.experiment_group
)
SELECT
    r.experiment_group,
    r.assigned_users,
    r.night_orders,
    ROUND(r.night_orders_per_user, 4) AS night_orders_per_assigned_user,
    ROUND(
        100.0 * (
            (SELECT night_orders_per_user FROM rates WHERE experiment_group = 'free_delivery')
            - (SELECT night_orders_per_user FROM rates WHERE experiment_group = 'control')
        ) / (SELECT night_orders_per_user FROM rates WHERE experiment_group = 'control'),
        2
    ) AS pct_lift_vs_control
FROM rates r
ORDER BY r.experiment_group DESC;
