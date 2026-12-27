"""
Phase 3: Build SQLite Database (`data/processed/zippto_night_owl.db`)
Executes `sql/schema.sql` and loads all cleaned fact tables, dimension tables,
cost tables, and raw audit table (`orders_raw`) into SQLite.
"""

from pathlib import Path
import sqlite3
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (
    RAW_DIR,
    PROCESSED_DIR,
    SQL_DIR,
    DB_PATH,
    load_cost_sheet,
    load_rider_cost_by_hour,
)


def build_database() -> None:
    print(f"[Phase 3] Building SQLite database at: {DB_PATH}")
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    try:
        # 1. Execute schema
        schema_sql = (SQL_DIR / "schema.sql").read_text(encoding="utf-8")
        conn.executescript(schema_sql)

        # 2. Load raw orders audit table (for SQL Q10 & Q11)
        raw_orders = pd.read_csv(RAW_DIR / "orders.csv", dtype={"is_test": str})
        raw_orders.to_sql("orders_raw", conn, if_exists="append", index=False, chunksize=25000)
        print(f"  - orders_raw: {len(raw_orders):,} rows")

        # 3. Load dimensions
        customers = pd.read_csv(RAW_DIR / "customers.csv")
        customers.to_sql("customers", conn, if_exists="append", index=False)
        print(f"  - customers: {len(customers):,} rows")

        stores = pd.read_csv(RAW_DIR / "stores.csv")
        stores["night_enabled"] = stores["night_enabled"].astype(int)
        stores.to_sql("stores", conn, if_exists="append", index=False)
        print(f"  - stores: {len(stores):,} rows")

        riders = pd.read_csv(RAW_DIR / "riders.csv")
        riders.to_sql("riders", conn, if_exists="append", index=False)
        print(f"  - riders: {len(riders):,} rows")

        exp = pd.read_csv(RAW_DIR / "experiment_assignment.csv")
        exp.to_sql("experiment_assignments", conn, if_exists="append", index=False)
        print(f"  - experiment_assignments: {len(exp):,} rows")

        # 4. Load cost tables
        rider_costs = load_rider_cost_by_hour()
        rider_costs.to_sql("cost_rider_by_hour", conn, if_exists="append", index=False)

        cost_sheet = load_cost_sheet()
        cost_params = pd.DataFrame([
            ("gross_margin_on_goods", float(cost_sheet["gross_margin_on_goods"]), "22% gross margin on (GMV - discount)"),
            ("packaging_cost_per_order", float(cost_sheet["packaging_cost_per_order"]), "INR per delivered order"),
            ("night_store_cost_per_store_per_night_inr", float(cost_sheet["night_store_cost_per_store_per_night_inr"]), "Fixed INR per night-enabled store per night since launch"),
        ], columns=["param_name", "param_value", "notes"])
        cost_params.to_sql("cost_parameters", conn, if_exists="append", index=False)

        # 5. Load cleaned fact tables
        orders_cols = [
            "order_id", "customer_id", "store_id", "rider_id", "city",
            "created_at_ist", "order_date_ist", "order_hour_ist", "hour_band",
            "day_of_week", "week_number", "week_start_date", "is_night",
            "day_night", "is_since_launch", "source_system", "was_utc",
            "status", "gmv", "discount", "delivery_fee", "promo_code",
            "promised_minutes", "delivered_minutes", "is_on_time",
            "refund_amount", "is_refunded", "net_gmv", "night_enabled",
            "experiment_group", "rider_cost_per_order", "packaging_cost",
            "night_store_cost_allocated",
        ]
        orders = pd.read_csv(PROCESSED_DIR / "orders_delivered_clean.csv", usecols=orders_cols)
        orders["was_utc"] = orders["was_utc"].astype(int)
        orders.to_sql("orders", conn, if_exists="append", index=False, chunksize=25000)
        print(f"  - orders: {len(orders):,} rows")

        refunds = pd.read_csv(PROCESSED_DIR / "refunds_clean.csv")
        refunds["was_utc"] = refunds["was_utc"].astype(int)
        refunds.to_sql("refunds", conn, if_exists="append", index=False)
        print(f"  - refunds: {len(refunds):,} rows")

        cancelled = pd.read_csv(PROCESSED_DIR / "cancelled_orders_clean.csv")
        cancelled["was_utc"] = cancelled["was_utc"].astype(int)
        cancelled.to_sql("cancelled_orders", conn, if_exists="append", index=False)
        print(f"  - cancelled_orders: {len(cancelled):,} rows")

        sn = pd.read_csv(PROCESSED_DIR / "store_nights.csv")
        sn_cols = ["store_id", "city", "night_date", "night_order_count", "fixed_night_cost", "has_zero_orders"]
        sn[sn_cols].to_sql("store_nights", conn, if_exists="append", index=False)
        print(f"  - store_nights: {len(sn):,} rows")

        conn.commit()
        size_mb = DB_PATH.stat().st_size / (1024 * 1024)
        print(f"[Phase 3] Database built successfully ({size_mb:.2f} MB).")
    finally:
        conn.close()


if __name__ == "__main__":
    build_database()
