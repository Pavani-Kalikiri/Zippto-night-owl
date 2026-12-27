"""
Phase 4 & Phase 5: 12 Business Questions (M3) + Unit Economics Deep Dive (M2)
Validates every single calculation independently using Python/Pandas AND SQLite SQL,
and saves structured JSON/CSV outputs to data/processed/.
"""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (
    PROCESSED_DIR,
    load_clean_tables,
    load_cost_sheet,
    get_db_connection,
)


def run_sql(sql: str) -> pd.DataFrame:
    with get_db_connection(read_only=True) as conn:
        return pd.read_sql_query(sql, conn)


def compute_12_questions(tables: dict[str, pd.DataFrame], cost_sheet: dict) -> dict:
    """Compute all 12 business questions in Pandas AND cross-check against SQLite."""
    df = tables["orders_delivered"]
    sn = tables["store_nights"]
    exp = tables["experiment"]
    margin = float(cost_sheet["gross_margin_on_goods"])

    since = df.loc[df["is_since_launch"] == 1].copy()
    night = since.loc[since["is_night"] == 1]
    day = since.loc[since["is_night"] == 0]

    # --- Q1 ---
    q1_py = int(len(df))
    q1_sql = int(run_sql("SELECT COUNT(*) AS v FROM orders").iloc[0, 0])
    assert q1_py == q1_sql, f"Q1 mismatch: {q1_py} vs {q1_sql}"

    # --- Q2 ---
    q2_py = (
        since.groupby("city", as_index=False)
        .agg(orders=("order_id", "count"), gross_gmv=("gmv", "sum"), refunds=("refund_amount", "sum"))
    )
    q2_py["net_gmv"] = (q2_py["gross_gmv"] - q2_py["refunds"]).round(2)
    q2_py = q2_py.sort_values("net_gmv", ascending=False).reset_index(drop=True)
    q2_py["rank"] = q2_py.index + 1

    q2_sql = run_sql("""
        SELECT city, ROUND(SUM(gmv - refund_amount), 2) AS net_gmv
        FROM orders WHERE is_since_launch = 1 GROUP BY city ORDER BY net_gmv DESC
    """)
    for _, r in q2_py.iterrows():
        sv = float(q2_sql.loc[q2_sql["city"] == r["city"], "net_gmv"].iloc[0])
        assert abs(r["net_gmv"] - sv) < 0.05, f"Q2 mismatch {r['city']}: {r['net_gmv']} vs {sv}"

    # --- Q3 ---
    q3_py = round(100.0 * len(night) / len(since), 2)
    q3_sql = float(run_sql("""
        SELECT ROUND(100.0 * SUM(is_night) / COUNT(*), 2) FROM orders WHERE is_since_launch = 1
    """).iloc[0, 0])
    assert abs(q3_py - q3_sql) < 0.01

    # --- Q4 ---
    q4_night_py = round(float(night["gmv"].mean()), 2)
    q4_day_py = round(float(day["gmv"].mean()), 2)
    q4_sql = run_sql("""
        SELECT day_night, ROUND(AVG(gmv), 2) AS aov FROM orders WHERE is_since_launch = 1 GROUP BY day_night
    """).set_index("day_night")["aov"].to_dict()
    assert abs(q4_night_py - q4_sql["Night"]) < 0.02
    assert abs(q4_day_py - q4_sql["Day"]) < 0.02

    # --- Q5 ---
    q5_night_py = round(100.0 * night["is_on_time"].mean(), 2)
    q5_day_py = round(100.0 * day["is_on_time"].mean(), 2)
    q5_sql = run_sql("""
        SELECT day_night, ROUND(100.0 * SUM(is_on_time) / COUNT(*), 2) AS ot
        FROM orders WHERE is_since_launch = 1 GROUP BY day_night
    """).set_index("day_night")["ot"].to_dict()
    assert abs(q5_night_py - q5_sql["Night"]) < 0.01
    assert abs(q5_day_py - q5_sql["Day"]) < 0.01

    # --- Q6 (exact store_nights fixed cost including zero-order nights!) ---
    total_fixed_store_cost = float(sn["fixed_night_cost"].sum())

    night_net_rev = float((margin * (night["gmv"] - night["discount"]) + night["delivery_fee"]).sum())
    night_rider = float(night["rider_cost_per_order"].sum())
    night_pkg = float(night["packaging_cost"].sum())
    night_cm_total = night_net_rev - night_rider - night_pkg - total_fixed_store_cost
    q6_night_py = round(night_cm_total / len(night), 2)

    day_net_rev = float((margin * (day["gmv"] - day["discount"]) + day["delivery_fee"]).sum())
    day_rider = float(day["rider_cost_per_order"].sum())
    day_pkg = float(day["packaging_cost"].sum())
    day_cm_total = day_net_rev - day_rider - day_pkg
    q6_day_py = round(day_cm_total / len(day), 2)

    # Also compute refund-adjusted sensitivity (22% of (GMV - refund - discount) + fee)
    night_net_rev_ref = float((margin * (night["gmv"] - night["refund_amount"] - night["discount"]) + night["delivery_fee"]).sum())
    q6_night_ref_adj = round((night_net_rev_ref - night_rider - night_pkg - total_fixed_store_cost) / len(night), 2)
    day_net_rev_ref = float((margin * (day["gmv"] - day["refund_amount"] - day["discount"]) + day["delivery_fee"]).sum())
    q6_day_ref_adj = round((day_net_rev_ref - day_rider - day_pkg) / len(day), 2)

    # Full unrecovered refund sensitivity (subtract full refund_amount)
    q6_night_full_ref = round((night_cm_total - float(night["refund_amount"].sum())) / len(night), 2)
    q6_day_full_ref = round((day_cm_total - float(day["refund_amount"].sum())) / len(day), 2)

    # SQL validation for Q6
    q6_sql = run_sql("""
        WITH oa AS (
            SELECT is_night, day_night, COUNT(*) AS cnt,
                   SUM(0.22 * (gmv - discount) + delivery_fee) AS nr,
                   SUM(rider_cost_per_order) AS rc, SUM(packaging_cost) AS pc
            FROM orders WHERE is_since_launch = 1 GROUP BY is_night, day_night
        ), sc AS (SELECT SUM(fixed_night_cost) AS fc FROM store_nights)
        SELECT day_night, ROUND((nr - rc - pc - CASE WHEN is_night=1 THEN sc.fc ELSE 0 END) / cnt, 2) AS cm_po
        FROM oa CROSS JOIN sc
    """).set_index("day_night")["cm_po"].to_dict()
    assert abs(q6_night_py - q6_sql["Night"]) < 0.02
    assert abs(q6_day_py - q6_sql["Day"]) < 0.02

    # --- Q7 ---
    q7_city = (
        night.groupby("city", as_index=False)
        .agg(
            night_orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            discount=("discount", "sum"),
            delivery_fee=("delivery_fee", "sum"),
            refunds=("refund_amount", "sum"),
            rider_cost=("rider_cost_per_order", "sum"),
            packaging_cost=("packaging_cost", "sum"),
        )
    )
    city_sc = sn.groupby("city", as_index=False).agg(
        fixed_store_cost=("fixed_night_cost", "sum"),
        zero_order_store_nights=("has_zero_orders", "sum"),
    )
    q7_city = q7_city.merge(city_sc, on="city", how="left")
    q7_city["net_revenue"] = margin * (q7_city["gmv"] - q7_city["discount"]) + q7_city["delivery_fee"]
    q7_city["cm_before_store_cost"] = q7_city["net_revenue"] - q7_city["rider_cost"] - q7_city["packaging_cost"]
    q7_city["total_cm"] = q7_city["cm_before_store_cost"] - q7_city["fixed_store_cost"]
    q7_city["cm_per_order"] = (q7_city["total_cm"] / q7_city["night_orders"]).round(2)
    q7_city["store_cost_per_order"] = (q7_city["fixed_store_cost"] / q7_city["night_orders"]).round(2)
    q7_city["orders_per_store_night"] = (q7_city["night_orders"] / (4 * 56)).round(2)
    q7_city = q7_city.sort_values("cm_per_order", ascending=True).reset_index(drop=True)
    worst_city = q7_city.iloc[0]["city"]

    q7_sql = run_sql("""
        WITH cn AS (
            SELECT city, COUNT(*) AS n, SUM(0.22*(gmv-discount)+delivery_fee) AS nr,
                   SUM(rider_cost_per_order) AS rc, SUM(packaging_cost) AS pc
            FROM orders WHERE is_since_launch=1 AND is_night=1 GROUP BY city
        ), sc AS (SELECT city, SUM(fixed_night_cost) AS fc FROM store_nights GROUP BY city)
        SELECT cn.city, ROUND((nr - rc - pc - fc) / n, 2) AS cm_po
        FROM cn JOIN sc ON cn.city = sc.city ORDER BY cm_po ASC
    """)
    assert worst_city == q7_sql.iloc[0]["city"]

    # --- Q8 ---
    cust_night_cnt = night.groupby("customer_id")["order_id"].count()
    n_night_custs = int(len(cust_night_cnt))
    n_repeat_custs = int((cust_night_cnt >= 2).sum())
    q8_py = round(100.0 * n_repeat_custs / n_night_custs, 2)
    q8_sql = float(run_sql("""
        WITH c AS (SELECT customer_id, COUNT(*) AS n FROM orders WHERE is_since_launch=1 AND is_night=1 GROUP BY customer_id)
        SELECT ROUND(100.0 * SUM(CASE WHEN n>=2 THEN 1 ELSE 0 END) / COUNT(*), 2) FROM c
    """).iloc[0, 0])
    assert abs(q8_py - q8_sql) < 0.01

    # --- Q9 ---
    q9_night_py = round(100.0 * night["refund_amount"].sum() / night["gmv"].sum(), 2)
    q9_day_py = round(100.0 * day["refund_amount"].sum() / day["gmv"].sum(), 2)
    q9_sql = run_sql("""
        SELECT day_night, ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 2) AS rr
        FROM orders WHERE is_since_launch = 1 GROUP BY day_night
    """).set_index("day_night")["rr"].to_dict()
    assert abs(q9_night_py - q9_sql["Night"]) < 0.01
    assert abs(q9_day_py - q9_sql["Day"]) < 0.01

    # --- Q10 ---
    q10_sql = int(run_sql("SELECT COUNT(*) - COUNT(DISTINCT order_id) FROM orders_raw").iloc[0, 0])
    audit = json.loads((PROCESSED_DIR / "cleaning_audit.json").read_text(encoding="utf-8"))
    q10_py = int(audit["deduplication"]["total_duplicate_rows_removed"])
    assert q10_py == q10_sql

    # --- Q11 ---
    q11_sql = int(run_sql("SELECT COUNT(*) FROM orders_raw WHERE created_at LIKE '%Z'").iloc[0, 0])
    q11_py = int(audit["timestamps"]["raw_utc_rows"])
    assert q11_py == q11_sql

    # --- Q12 ---
    assigned_counts = exp["experiment_group"].value_counts().to_dict()
    night_by_grp = night["experiment_group"].value_counts().to_dict()
    fd_rate = night_by_grp["free_delivery"] / assigned_counts["free_delivery"]
    ct_rate = night_by_grp["control"] / assigned_counts["control"]
    q12_lift = round(100.0 * (fd_rate - ct_rate) / ct_rate, 2)

    q12_sql = run_sql("""
        WITH night_by_cust AS (
            SELECT customer_id, COUNT(*) AS n_night
            FROM orders
            WHERE is_since_launch = 1 AND is_night = 1
            GROUP BY customer_id
        ),
        joined AS (
            SELECT ea.experiment_group,
                   COALESCE(nc.n_night, 0) AS n_night
            FROM experiment_assignments ea
            LEFT JOIN night_by_cust nc ON ea.customer_id = nc.customer_id
        )
        SELECT experiment_group,
               COUNT(*) AS u,
               SUM(n_night) AS n,
               ROUND(1.0 * SUM(n_night) / COUNT(*), 4) AS rate
        FROM joined
        GROUP BY experiment_group
    """).set_index("experiment_group")["rate"].to_dict()
    assert abs(round(fd_rate, 4) - q12_sql["free_delivery"]) < 0.0005
    assert abs(round(ct_rate, 4) - q12_sql["control"]) < 0.0005

    return {
        "q1_delivered_orders_16w": q1_py,
        "q2_net_gmv_by_city": q2_py.to_dict(orient="records"),
        "q3_night_share_pct": q3_py,
        "q3_night_orders": int(len(night)),
        "q3_total_since_launch": int(len(since)),
        "q4_aov_night": q4_night_py,
        "q4_aov_day": q4_day_py,
        "q5_on_time_night_pct": q5_night_py,
        "q5_on_time_day_pct": q5_day_py,
        "q6_cm_night_per_order": q6_night_py,
        "q6_cm_day_per_order": q6_day_py,
        "q6_night_cm_total": round(night_cm_total, 2),
        "q6_day_cm_total": round(day_cm_total, 2),
        "q6_night_store_cost_total": round(total_fixed_store_cost, 2),
        "q6_night_cm_refund_margin_adj_per_order": q6_night_ref_adj,
        "q6_day_cm_refund_margin_adj_per_order": q6_day_ref_adj,
        "q6_night_cm_full_refund_deducted_per_order": q6_night_full_ref,
        "q6_day_cm_full_refund_deducted_per_order": q6_day_full_ref,
        "q6_night_breakdown": {
            "orders": int(len(night)),
            "gmv": round(float(night["gmv"].sum()), 2),
            "discounts": round(float(night["discount"].sum()), 2),
            "delivery_fees": round(float(night["delivery_fee"].sum()), 2),
            "refunds": round(float(night["refund_amount"].sum()), 2),
            "net_revenue": round(night_net_rev, 2),
            "rider_cost": round(night_rider, 2),
            "packaging_cost": round(night_pkg, 2),
            "night_store_cost": round(total_fixed_store_cost, 2),
            "cm_before_store_cost": round(night_net_rev - night_rider - night_pkg, 2),
            "cm_total": round(night_cm_total, 2),
        },
        "q6_day_breakdown": {
            "orders": int(len(day)),
            "gmv": round(float(day["gmv"].sum()), 2),
            "discounts": round(float(day["discount"].sum()), 2),
            "delivery_fees": round(float(day["delivery_fee"].sum()), 2),
            "refunds": round(float(day["refund_amount"].sum()), 2),
            "net_revenue": round(day_net_rev, 2),
            "rider_cost": round(day_rider, 2),
            "packaging_cost": round(day_pkg, 2),
            "night_store_cost": 0.0,
            "cm_total": round(day_cm_total, 2),
        },
        "q7_worst_city": worst_city,
        "q7_city_night_ue": q7_city.round(2).to_dict(orient="records"),
        "q8_night_repeat_rate_pct": q8_py,
        "q8_night_customers": n_night_custs,
        "q8_repeat_night_customers": n_repeat_custs,
        "q9_refund_rate_night_pct": q9_night_py,
        "q9_refund_rate_day_pct": q9_day_py,
        "q10_duplicate_rows_removed": q10_py,
        "q10_duplicate_rows_if_test_dropped_first": int(audit["deduplication"]["dupes_removed_if_test_dropped_first"]),
        "q11_raw_utc_rows": q11_py,
        "q12_assigned_free_delivery": int(assigned_counts["free_delivery"]),
        "q12_assigned_control": int(assigned_counts["control"]),
        "q12_night_orders_free_delivery": int(night_by_grp["free_delivery"]),
        "q12_night_orders_control": int(night_by_grp["control"]),
        "q12_rate_free_delivery": round(fd_rate, 4),
        "q12_rate_control": round(ct_rate, 4),
        "q12_pct_lift": q12_lift,
    }


def compute_unit_economics_tables(tables: dict[str, pd.DataFrame], cost_sheet: dict) -> dict[str, pd.DataFrame]:
    """Build detailed Unit Economics DataFrames (hour, hour band, city, week, day vs night)."""
    df = tables["orders_delivered"]
    sn = tables["store_nights"]
    since = df.loc[df["is_since_launch"] == 1].copy()
    margin = float(cost_sheet["gross_margin_on_goods"])
    since["net_revenue"] = margin * (since["gmv"] - since["discount"]) + since["delivery_fee"]
    since["cm_before_store"] = since["net_revenue"] - since["rider_cost_per_order"] - since["packaging_cost"]
    since["cm_after_alloc"] = since["cm_before_store"] - since["night_store_cost_allocated"]

    # By hour (note: allocated store cost sums to total store cost of non-zero store-nights;
    # zero-order store-night costs are explicitly surfaced in the report & weekly/city tables)
    ue_hour = (
        since.groupby(["order_hour_ist", "day_night"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            aov=("gmv", "mean"),
            discounts=("discount", "sum"),
            delivery_fees=("delivery_fee", "sum"),
            net_revenue=("net_revenue", "sum"),
            rider_cost=("rider_cost_per_order", "sum"),
            packaging_cost=("packaging_cost", "sum"),
            allocated_store_cost=("night_store_cost_allocated", "sum"),
            cm_before_store=("cm_before_store", "sum"),
            cm_total=("cm_after_alloc", "sum"),
        )
    )
    ue_hour["cm_before_store_per_order"] = (ue_hour["cm_before_store"] / ue_hour["orders"]).round(2)
    ue_hour["cm_per_order"] = (ue_hour["cm_total"] / ue_hour["orders"]).round(2)

    # By hour band
    ue_band = (
        since.groupby("hour_band", as_index=False)
        .agg(
            orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            aov=("gmv", "mean"),
            net_revenue=("net_revenue", "sum"),
            rider_cost=("rider_cost_per_order", "sum"),
            packaging_cost=("packaging_cost", "sum"),
            allocated_store_cost=("night_store_cost_allocated", "sum"),
            cm_before_store=("cm_before_store", "sum"),
            cm_total=("cm_after_alloc", "sum"),
        )
        .sort_values("hour_band")
    )
    ue_band["cm_per_order"] = (ue_band["cm_total"] / ue_band["orders"]).round(2)

    # By week (night orders with exact store_nights fixed cost per week!)
    sn_w = sn.copy()
    sn_w["week_number"] = ((sn_w["night_date"] - pd.Timestamp("2026-08-03")).dt.days // 7 + 1).astype(int)
    weekly_sc = sn_w.groupby("week_number", as_index=False).agg(
        fixed_store_cost=("fixed_night_cost", "sum"),
        zero_order_store_nights=("has_zero_orders", "sum"),
    )
    ue_week_night = (
        since.loc[since["is_night"] == 1]
        .groupby(["week_number", "week_start_date"], as_index=False)
        .agg(
            night_orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            aov=("gmv", "mean"),
            net_revenue=("net_revenue", "sum"),
            rider_cost=("rider_cost_per_order", "sum"),
            packaging_cost=("packaging_cost", "sum"),
            cm_before_store=("cm_before_store", "sum"),
            on_time_pct=("is_on_time", lambda s: 100.0 * s.mean()),
        )
        .merge(weekly_sc, on="week_number", how="left")
    )
    ue_week_night["total_cm"] = ue_week_night["cm_before_store"] - ue_week_night["fixed_store_cost"]
    ue_week_night["cm_per_order"] = (ue_week_night["total_cm"] / ue_week_night["night_orders"]).round(2)

    # Cross-sell / overlap: do night customers also order during daytime?
    since_night_custs = set(since.loc[since["is_night"] == 1, "customer_id"])
    since_day_custs = set(since.loc[since["is_night"] == 0, "customer_id"])
    overlap_custs = len(since_night_custs & since_day_custs)

    # Breakeven analysis by city (how many orders per store-night needed to break even?)
    city_breakeven = (
        since.loc[since["is_night"] == 1]
        .groupby("city", as_index=False)
        .agg(
            night_orders=("order_id", "count"),
            cm_before_store_per_order=("cm_before_store", "mean"),
        )
    )
    city_breakeven["orders_per_store_night_actual"] = (city_breakeven["night_orders"] / (4 * 56)).round(2)
    city_breakeven["orders_per_store_night_breakeven"] = np.where(
        city_breakeven["cm_before_store_per_order"] > 0,
        (2300.0 / city_breakeven["cm_before_store_per_order"]).round(2),
        np.nan,
    )

    # Save CSVs for dashboard & reporting
    ue_hour.round(2).to_csv(PROCESSED_DIR / "ue_by_hour.csv", index=False)
    ue_band.round(2).to_csv(PROCESSED_DIR / "ue_by_hour_band.csv", index=False)
    ue_week_night.round(2).to_csv(PROCESSED_DIR / "ue_by_week_night.csv", index=False)
    city_breakeven.round(2).to_csv(PROCESSED_DIR / "city_breakeven_night.csv", index=False)

    return {
        "ue_hour": ue_hour.round(2),
        "ue_band": ue_band.round(2),
        "ue_week_night": ue_week_night.round(2),
        "city_breakeven": city_breakeven.round(2),
        "night_day_overlap": {
            "night_customers": len(since_night_custs),
            "day_customers": len(since_day_custs),
            "both_night_and_day": overlap_custs,
            "pct_night_customers_also_day": round(100.0 * overlap_custs / len(since_night_custs), 2),
        },
    }


def run_analysis() -> dict:
    print("[Phase 4/5] Running business questions & unit economics (Python + SQL validation) ...")
    tables = load_clean_tables()
    cost_sheet = load_cost_sheet()
    ans = compute_12_questions(tables, cost_sheet)
    compute_unit_economics_tables(tables, cost_sheet)

    (PROCESSED_DIR / "business_answers.json").write_text(json.dumps(ans, indent=2), encoding="utf-8")
    print("[Phase 4/5] ALL 12 SQL vs Python assertions PASSED!")
    return ans


if __name__ == "__main__":
    run_analysis()
