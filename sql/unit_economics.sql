-- =============================================================================
-- Zippto Night Owl - Unit Economics Deep Dive Queries (SQLite)
-- File: sql/unit_economics.sql
-- Purpose: Contribution margin by hour, hour band, city, day/night, and week.
-- =============================================================================

-- UE1: Contribution margin by IST hour since launch
--      Night store cost (total from store_nights) allocated proportionally across night hours
--      by order share for display; exact store-night totals reported separately.
WITH total_sc AS (
    SELECT SUM(fixed_night_cost) AS total_fixed FROM store_nights
),
total_night_orders AS (
    SELECT COUNT(*) AS n_night FROM orders WHERE is_since_launch = 1 AND is_night = 1
)
SELECT
    o.order_hour_ist AS hour_ist,
    o.day_night,
    COUNT(*) AS orders,
    ROUND(SUM(o.gmv), 2) AS gmv,
    ROUND(SUM(o.discount), 2) AS discounts,
    ROUND(SUM(o.delivery_fee), 2) AS delivery_fees,
    ROUND(SUM(0.22 * (o.gmv - o.discount) + o.delivery_fee), 2) AS net_revenue,
    ROUND(SUM(o.rider_cost_per_order), 2) AS rider_cost,
    ROUND(SUM(o.packaging_cost), 2) AS packaging_cost,
    ROUND(SUM(CASE WHEN o.is_night = 1 THEN o.night_store_cost_allocated ELSE 0.0 END), 2) AS allocated_store_cost,
    ROUND(
        SUM(0.22 * (o.gmv - o.discount) + o.delivery_fee - o.rider_cost_per_order - o.packaging_cost)
        / COUNT(*),
        2
    ) AS cm_before_store_cost_per_order,
    ROUND(
        SUM(0.22 * (o.gmv - o.discount) + o.delivery_fee - o.rider_cost_per_order - o.packaging_cost
            - CASE WHEN o.is_night = 1 THEN o.night_store_cost_allocated ELSE 0.0 END)
        / COUNT(*),
        2
    ) AS cm_after_allocated_store_cost_per_order
FROM orders o
WHERE o.is_since_launch = 1
GROUP BY o.order_hour_ist, o.day_night
ORDER BY o.order_hour_ist;

-- UE2: Contribution margin by hour band since launch
SELECT
    hour_band,
    COUNT(*) AS orders,
    ROUND(AVG(gmv), 2) AS aov,
    ROUND(SUM(0.22 * (gmv - discount) + delivery_fee), 2) AS net_revenue,
    ROUND(SUM(rider_cost_per_order), 2) AS rider_cost,
    ROUND(SUM(packaging_cost), 2) AS packaging_cost,
    ROUND(SUM(night_store_cost_allocated), 2) AS allocated_store_cost,
    ROUND(
        SUM(0.22 * (gmv - discount) + delivery_fee - rider_cost_per_order - packaging_cost - night_store_cost_allocated),
        2
    ) AS total_cm_order_allocated,
    ROUND(
        SUM(0.22 * (gmv - discount) + delivery_fee - rider_cost_per_order - packaging_cost - night_store_cost_allocated)
        / COUNT(*),
        2
    ) AS cm_per_order
FROM orders
WHERE is_since_launch = 1
GROUP BY hour_band
ORDER BY hour_band;

-- UE3: Weekly night unit economics (Weeks 9 to 16, exact store_nights cost per week)
WITH weekly_orders AS (
    SELECT
        week_number,
        week_start_date,
        COUNT(*) AS night_orders,
        SUM(gmv) AS gmv,
        SUM(0.22 * (gmv - discount) + delivery_fee) AS net_revenue,
        SUM(rider_cost_per_order) AS rider_cost,
        SUM(packaging_cost) AS packaging_cost
    FROM orders
    WHERE is_since_launch = 1 AND is_night = 1
    GROUP BY week_number, week_start_date
),
weekly_sc AS (
    SELECT
        CAST((julianday(night_date) - julianday('2026-08-03')) / 7 AS INTEGER) + 1 AS week_number,
        SUM(fixed_night_cost) AS fixed_store_cost,
        SUM(has_zero_orders) AS zero_order_store_nights
    FROM store_nights
    GROUP BY week_number
)
SELECT
    wo.week_number,
    wo.week_start_date,
    wo.night_orders,
    ROUND(wo.net_revenue, 2) AS net_revenue,
    ROUND(wo.rider_cost, 2) AS rider_cost,
    ROUND(wo.packaging_cost, 2) AS packaging_cost,
    ROUND(ws.fixed_store_cost, 2) AS fixed_store_cost,
    ws.zero_order_store_nights,
    ROUND(wo.net_revenue - wo.rider_cost - wo.packaging_cost - ws.fixed_store_cost, 2) AS total_night_cm,
    ROUND((wo.net_revenue - wo.rider_cost - wo.packaging_cost - ws.fixed_store_cost) / wo.night_orders, 2) AS cm_per_night_order
FROM weekly_orders wo
JOIN weekly_sc ws ON wo.week_number = ws.week_number
ORDER BY wo.week_number;
