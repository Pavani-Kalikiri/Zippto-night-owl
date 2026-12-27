"""
Phase 2: Data Cleaning & Data Quality Report (Mandatory M1)
Project: Zippto Night Owl – Are Late-Night Orders Making or Losing Money?

Reads untouched files from data/raw/, detects and fixes every data-quality issue,
preserves complete audit counts (before/after each step), and saves cleaned datasets
plus cleaning_audit.json to data/processed/.
"""

from datetime import datetime
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

# Allow running directly as `python src/data_cleaning.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (
    RAW_DIR,
    PROCESSED_DIR,
    STUDY_START_DATE,
    LAUNCH_TS_IST,
    LAUNCH_DATE_IST,
    CITY_CANONICAL_MAP,
    get_hour_band,
    load_cost_sheet,
    load_rider_cost_by_hour,
)


def convert_mixed_timestamps_to_ist(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, dict]:
    """
    Convert mixed UTC ('legacy_pos', ending in 'Z') and naive IST ('app')
    timestamps into timezone-naive IST datetimes.
    Returns (ist_series, is_utc_bool_series, audit_metrics).
    """
    raw_ts = df["created_at"].astype(str)
    is_utc = raw_ts.str.endswith("Z")

    ist_ts = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")

    # Parse UTC rows and add +5h30m to convert to IST
    utc_dt = pd.to_datetime(raw_ts[is_utc], format="%Y-%m-%dT%H:%M:%SZ", errors="coerce")
    if utc_dt.isna().any():
        raise ValueError(f"Failed to parse {utc_dt.isna().sum()} UTC timestamps.")
    ist_ts.loc[is_utc] = utc_dt + pd.Timedelta(hours=5, minutes=30)

    # Parse naive IST rows directly
    app_dt = pd.to_datetime(raw_ts[~is_utc], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    if app_dt.isna().any():
        raise ValueError(f"Failed to parse {app_dt.isna().sum()} IST timestamps.")
    ist_ts.loc[~is_utc] = app_dt

    # Measure boundary flips on UTC rows if timezone conversion were skipped
    ist_for_utc = ist_ts.loc[is_utc]
    utc_night_flag = utc_dt.dt.hour < 4
    ist_night_flag = ist_for_utc.dt.hour < 4
    utc_launch_flag = utc_dt >= LAUNCH_TS_IST
    ist_launch_flag = ist_for_utc >= LAUNCH_TS_IST

    metrics = {
        "raw_utc_rows": int(is_utc.sum()),
        "raw_ist_rows": int((~is_utc).sum()),
        "utc_night_day_flips": int((utc_night_flag != ist_night_flag).sum()),
        "utc_launch_boundary_flips": int((utc_launch_flag != ist_launch_flag).sum()),
        "utc_calendar_date_flips": int((utc_dt.dt.date != ist_for_utc.dt.date).sum()),
        "raw_utc_by_source": df.loc[is_utc, "source_system"].value_counts().to_dict(),
    }
    return ist_ts, is_utc, metrics


def run_cleaning() -> dict:
    """Execute the full Phase 2 cleaning pipeline and write outputs + report."""
    print("[Phase 2] Loading raw datasets from data/raw/ ...")
    raw_orders = pd.read_csv(RAW_DIR / "orders.csv")
    customers = pd.read_csv(RAW_DIR / "customers.csv")
    stores = pd.read_csv(RAW_DIR / "stores.csv")
    riders = pd.read_csv(RAW_DIR / "riders.csv")
    experiment = pd.read_csv(RAW_DIR / "experiment_assignment.csv")
    rider_costs = load_rider_cost_by_hour()
    cost_sheet = load_cost_sheet()

    n_raw = len(raw_orders)
    audit: dict = {"raw_rows": n_raw}

    # --- 1. Audit exact full-row duplicates BEFORE normalization ---
    exact_dupes_before_norm = int(raw_orders.duplicated(keep="first").sum())
    audit["exact_full_row_dupes_before_norm"] = exact_dupes_before_norm

    df = raw_orders.copy()

    # --- 2. Standardize city spellings ---
    raw_city_counts = df["city"].value_counts(dropna=False).to_dict()
    df["city_raw"] = df["city"]
    df["city"] = df["city"].astype(str).str.strip().str.lower().map(CITY_CANONICAL_MAP)
    if df["city"].isna().any():
        bad = df.loc[df["city"].isna(), "city_raw"].unique().tolist()
        raise ValueError(f"Unmapped cities found: {bad}")

    non_canonical_city_rows = int((df["city_raw"] != df["city"]).sum())
    # Cross-check against stores.csv
    store_city_map = stores.set_index("store_id")["city"].to_dict()
    city_store_mismatches = int((df["city"] != df["store_id"].map(store_city_map)).sum())
    audit["city_spelling"] = {
        "distinct_raw_spellings": len(raw_city_counts),
        "raw_spelling_counts": raw_city_counts,
        "rows_standardized": non_canonical_city_rows,
        "store_city_mismatches": city_store_mismatches,
    }

    # --- 3. Convert mixed UTC / IST timestamps to IST ---
    df["created_at_ist"], df["was_utc"], tz_metrics = convert_mixed_timestamps_to_ist(df)
    audit["timestamps"] = tz_metrics

    # --- 4. Standardize data types & missing strings ---
    df["is_test"] = df["is_test"].astype(bool)
    df["status"] = df["status"].astype(str).str.strip().str.upper()
    df["promo_code"] = df["promo_code"].fillna("").astype(str).str.strip().replace("", np.nan)
    df["gmv"] = pd.to_numeric(df["gmv"], errors="raise")
    df["discount"] = pd.to_numeric(df["discount"], errors="raise")
    df["delivery_fee"] = pd.to_numeric(df["delivery_fee"], errors="raise")
    df["promised_minutes"] = pd.to_numeric(df["promised_minutes"], errors="raise").astype(int)
    df["delivered_minutes"] = pd.to_numeric(df["delivered_minutes"], errors="raise")

    # Audit status casing & missingness
    audit["raw_status_counts"] = df["status"].value_counts().to_dict()
    audit["raw_promo_missing"] = int(df["promo_code"].isna().sum())
    audit["raw_delivered_min_missing_by_status"] = (
        df.loc[df["delivered_minutes"].isna(), "status"].value_counts().to_dict()
    )

    # --- 5. Verify duplicate order_ids match on all normalized core fields ---
    core_cols = [
        "customer_id", "store_id", "rider_id", "city", "created_at_ist",
        "status", "gmv", "discount", "delivery_fee", "promised_minutes",
        "is_test",
    ]
    dupe_mask_all = df.duplicated(subset=["order_id"], keep=False)
    # Count unique normalized tuples per duplicated order_id (treating NaN equal via fillna)
    check_df = df.loc[dupe_mask_all, ["order_id"] + core_cols].copy()
    for c in ["created_at_ist"]:
        check_df[c] = check_df[c].astype(str)
    n_conflicting_oids = int(
        (check_df.drop_duplicates().groupby("order_id").size() > 1).sum()
    )
    if n_conflicting_oids > 0:
        raise ValueError(f"Found {n_conflicting_oids} order_ids with conflicting core fields!")

    # Count duplicates before removing test orders (prefer 'app' row over 'legacy_pos' when keeping 1)
    df = df.sort_values(
        by=["order_id", "source_system"],
        ascending=[True, True],  # 'app' sorts before 'legacy_pos'
        kind="mergesort",
    )
    is_dupe_row = df.duplicated(subset=["order_id"], keep="first")
    dupes_df = df.loc[is_dupe_row].copy()

    n_dupes_removed = int(is_dupe_row.sum())
    n_test_dupes = int(dupes_df["is_test"].sum())
    n_non_exact_dupes = n_dupes_removed - exact_dupes_before_norm

    audit["deduplication"] = {
        "rows_before": n_raw,
        "exact_dupes_before_norm": exact_dupes_before_norm,
        "non_exact_dupes_caught_after_norm": n_non_exact_dupes,
        "total_duplicate_rows_removed": n_dupes_removed,
        "dupes_removed_if_test_dropped_first": n_dupes_removed - n_test_dupes,
        "dupes_by_status": dupes_df["status"].value_counts().to_dict(),
        "test_dupes": n_test_dupes,
        "conflicting_duplicate_order_ids": n_conflicting_oids,
        "rows_after": n_raw - n_dupes_removed,
    }

    df = df.loc[~is_dupe_row].copy()

    # --- 6. Remove test orders (is_test == True / C_TEST_QA) ---
    test_mask = df["is_test"] | (df["customer_id"] == "C_TEST_QA")
    test_df = df.loc[test_mask].copy()
    n_test_removed = int(test_mask.sum())
    audit["test_orders"] = {
        "rows_before": len(df),
        "unique_test_rows_removed": n_test_removed,
        "raw_test_rows_including_dupes": int(raw_orders["is_test"].astype(bool).sum()),
        "test_by_status": test_df["status"].value_counts().to_dict(),
        "test_customer_ids": sorted(test_df["customer_id"].unique().tolist()),
        "rows_after": len(df) - n_test_removed,
    }
    df = df.loc[~test_mask].copy()

    # --- 7. Separate statuses: DELIVERED, REFUNDED, CANCELLED ---
    status_after_clean = df["status"].value_counts().to_dict()
    refunds_df = df.loc[df["status"] == "REFUNDED"].copy()
    cancelled_df = df.loc[df["status"] == "CANCELLED"].copy()
    delivered_df = df.loc[df["status"] == "DELIVERED"].copy()

    # Validate refund linkage
    refunds_df["base_order_id"] = refunds_df["order_id"].str.replace(r"-R$", "", regex=True)
    refunds_df["refund_amount"] = refunds_df["gmv"].abs().round(2)
    delivered_ids = set(delivered_df["order_id"])
    orphan_refunds = int((~refunds_df["base_order_id"].isin(delivered_ids)).sum())
    if orphan_refunds > 0:
        raise ValueError(f"Found {orphan_refunds} refund rows not linked to DELIVERED orders!")

    # Verify 1 refund row per base_order_id
    multi_refund_bases = int((refunds_df["base_order_id"].value_counts() > 1).sum())
    # Check partial vs full refund
    ref_check = refunds_df[["base_order_id", "refund_amount"]].merge(
        delivered_df[["order_id", "gmv"]],
        left_on="base_order_id",
        right_on="order_id",
        how="left",
    )
    full_refunds = int((ref_check["refund_amount"] - ref_check["gmv"]).abs().lt(0.02).sum())
    partial_refunds = len(ref_check) - full_refunds

    audit["status_separation"] = {
        "rows_after_dedup_and_test": len(df),
        "delivered_rows": len(delivered_df),
        "refund_rows": len(refunds_df),
        "cancelled_rows": len(cancelled_df),
        "orphan_refunds": orphan_refunds,
        "multi_refund_orders": multi_refund_bases,
        "full_refunds": full_refunds,
        "partial_refunds": partial_refunds,
        "total_refund_amount_inr": round(float(refunds_df["refund_amount"].sum()), 2),
        "invalid_delivered_minutes_on_delivered": int(
            (delivered_df["delivered_minutes"].isna() | (delivered_df["delivered_minutes"] <= 0)).sum()
        ),
        "delivered_discount_gt_gmv": int((delivered_df["discount"] > delivered_df["gmv"]).sum()),
        "delivered_negative_gmv": int((delivered_df["gmv"] <= 0).sum()),
    }

    # --- 8. Engineer analytical fields on delivered orders ---
    study_start_ts = pd.Timestamp(STUDY_START_DATE)
    delivered_df["order_date_ist"] = delivered_df["created_at_ist"].dt.strftime("%Y-%m-%d")
    delivered_df["order_hour_ist"] = delivered_df["created_at_ist"].dt.hour.astype(int)
    delivered_df["hour_band"] = delivered_df["order_hour_ist"].map(get_hour_band)
    delivered_df["day_of_week"] = delivered_df["created_at_ist"].dt.day_name()
    delivered_df["day_of_week_num"] = delivered_df["created_at_ist"].dt.day_of_week.astype(int)  # 0=Mon
    delivered_df["days_since_start"] = (delivered_df["created_at_ist"].dt.normalize() - study_start_ts).dt.days
    delivered_df["week_number"] = (delivered_df["days_since_start"] // 7 + 1).astype(int)
    delivered_df["week_start_date"] = (
        study_start_ts + pd.to_timedelta((delivered_df["week_number"] - 1) * 7, unit="D")
    ).dt.strftime("%Y-%m-%d")
    delivered_df["is_night"] = (delivered_df["order_hour_ist"] < 4).astype(int)
    delivered_df["day_night"] = np.where(delivered_df["is_night"] == 1, "Night", "Day")
    delivered_df["is_since_launch"] = (delivered_df["created_at_ist"] >= LAUNCH_TS_IST).astype(int)
    delivered_df["is_on_time"] = (delivered_df["delivered_minutes"] <= delivered_df["promised_minutes"]).astype(int)

    # Join refund amount (positive INR) onto base delivered order (NO duplicate rows!)
    refund_lookup = (
        refunds_df.groupby("base_order_id", as_index=False)
        .agg(refund_amount=("refund_amount", "sum"), refund_created_at_ist=("created_at_ist", "min"))
    )
    delivered_df = delivered_df.merge(
        refund_lookup,
        left_on="order_id",
        right_on="base_order_id",
        how="left",
    ).drop(columns=["base_order_id"])
    delivered_df["refund_amount"] = delivered_df["refund_amount"].fillna(0.0).round(2)
    delivered_df["is_refunded"] = (delivered_df["refund_amount"] > 0).astype(int)
    delivered_df["net_gmv"] = (delivered_df["gmv"] - delivered_df["refund_amount"]).round(2)

    # Join store night_enabled, experiment_group, and hourly rider cost
    stores_slim = stores[["store_id", "night_enabled"]].copy()
    stores_slim["night_enabled"] = stores_slim["night_enabled"].astype(int)
    delivered_df = delivered_df.merge(stores_slim, on="store_id", how="left")
    delivered_df = delivered_df.merge(
        experiment[["customer_id", "experiment_group"]],
        on="customer_id",
        how="left",
    )
    delivered_df = delivered_df.merge(
        rider_costs.rename(columns={"hour": "order_hour_ist"}),
        on="order_hour_ist",
        how="left",
    )

    # --- 9. Unit economics columns (store_nights including ZERO-order store-nights!) ---
    margin_rate = float(cost_sheet["gross_margin_on_goods"])
    pkg_cost = float(cost_sheet["packaging_cost_per_order"])
    store_night_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])

    # Determine exact night window since launch
    delivered_max_date = delivered_df["created_at_ist"].dt.normalize().max()
    all_launch_nights = pd.date_range(start=LAUNCH_DATE_IST, end=delivered_max_date, freq="D")
    night_stores = stores.loc[stores["night_enabled"].astype(bool), ["store_id", "city"]].copy()

    # Cross join: every night-enabled store x every night since launch
    store_nights = (
        night_stores.assign(_k=1)
        .merge(pd.DataFrame({"night_date": all_launch_nights, "_k": 1}), on="_k")
        .drop(columns=["_k"])
    )
    store_nights["night_date_str"] = store_nights["night_date"].dt.strftime("%Y-%m-%d")

    night_orders_sn = (
        delivered_df.loc[(delivered_df["is_night"] == 1) & (delivered_df["is_since_launch"] == 1)]
        .groupby(["store_id", "order_date_ist"], as_index=False)
        .agg(night_order_count=("order_id", "count"))
    )
    store_nights = store_nights.merge(
        night_orders_sn,
        left_on=["store_id", "night_date_str"],
        right_on=["store_id", "order_date_ist"],
        how="left",
    ).drop(columns=["order_date_ist"])
    store_nights["night_order_count"] = store_nights["night_order_count"].fillna(0).astype(int)
    store_nights["fixed_night_cost"] = store_night_cost
    store_nights["cost_per_order_allocated"] = np.where(
        store_nights["night_order_count"] > 0,
        store_nights["fixed_night_cost"] / store_nights["night_order_count"],
        np.nan,
    )
    store_nights["has_zero_orders"] = (store_nights["night_order_count"] == 0).astype(int)

    zero_order_store_nights = int(store_nights["has_zero_orders"].sum())
    total_store_nights = len(store_nights)
    total_fixed_night_store_cost = float(store_nights["fixed_night_cost"].sum())

    # Allocate store-night fixed cost ONLY to store-nights with orders on order-level rows,
    # while ALWAYS adding zero-order store-night costs in store-night / aggregate totals!
    delivered_df = delivered_df.merge(
        store_nights[["store_id", "night_date_str", "night_order_count", "cost_per_order_allocated"]],
        left_on=["store_id", "order_date_ist"],
        right_on=["store_id", "night_date_str"],
        how="left",
    ).drop(columns=["night_date_str"])

    delivered_df["night_store_cost_allocated"] = np.where(
        (delivered_df["is_night"] == 1) & (delivered_df["is_since_launch"] == 1),
        delivered_df["cost_per_order_allocated"].fillna(0.0),
        0.0,
    )
    delivered_df = delivered_df.drop(columns=["cost_per_order_allocated"])

    # Net revenue per cost_sheet.json: 22% of (GMV - discount) + delivery_fee
    # Note: we ALSO compute net_revenue_after_refund = 22% of (GMV - refund_amount - discount) + delivery_fee
    # so we can transparently compare both conventions in Phase 5!
    delivered_df["net_revenue_gross"] = (
        margin_rate * (delivered_df["gmv"] - delivered_df["discount"]) + delivered_df["delivery_fee"]
    ).round(4)
    delivered_df["net_revenue_after_refund"] = (
        margin_rate * (delivered_df["gmv"] - delivered_df["refund_amount"] - delivered_df["discount"])
        + delivered_df["delivery_fee"]
    ).round(4)
    delivered_df["packaging_cost"] = pkg_cost
    delivered_df["cm_before_store_cost"] = (
        delivered_df["net_revenue_gross"] - delivered_df["rider_cost_per_order"] - pkg_cost
    ).round(4)
    delivered_df["cm_allocated_order_level"] = (
        delivered_df["cm_before_store_cost"] - delivered_df["night_store_cost_allocated"]
    ).round(4)
    delivered_df["cm_after_refund_allocated"] = (
        delivered_df["net_revenue_after_refund"]
        - delivered_df["rider_cost_per_order"]
        - pkg_cost
        - delivered_df["night_store_cost_allocated"]
    ).round(4)

    audit["store_nights"] = {
        "night_enabled_stores": len(night_stores),
        "launch_nights_count": len(all_launch_nights),
        "total_store_nights": total_store_nights,
        "zero_order_store_nights": zero_order_store_nights,
        "zero_order_store_night_cost_inr": zero_order_store_nights * store_night_cost,
        "total_fixed_night_store_cost_inr": total_fixed_night_store_cost,
        "night_date_min": all_launch_nights.min().strftime("%Y-%m-%d"),
        "night_date_max": all_launch_nights.max().strftime("%Y-%m-%d"),
        "zero_order_store_nights_by_city": (
            store_nights.loc[store_nights["has_zero_orders"] == 1, "city"].value_counts().to_dict()
        ),
    }

    # --- 10. Save processed datasets ---
    print("[Phase 2] Writing cleaned CSVs to data/processed/ ...")
    # Sort chronologically for readability
    delivered_df = delivered_df.sort_values(["created_at_ist", "order_id"]).reset_index(drop=True)
    refunds_df = refunds_df.sort_values(["created_at_ist", "order_id"]).reset_index(drop=True)
    cancelled_df = cancelled_df.sort_values(["created_at_ist", "order_id"]).reset_index(drop=True)

    # Also save date-formatted copies cleanly
    delivered_out = delivered_df.drop(columns=["days_since_start"])
    delivered_out.to_csv(PROCESSED_DIR / "orders_delivered_clean.csv", index=False)

    refund_cols = [
        "order_id", "base_order_id", "customer_id", "store_id", "rider_id", "city",
        "created_at_ist", "was_utc", "source_system", "status", "gmv", "refund_amount",
        "discount", "delivery_fee", "promised_minutes",
    ]
    refunds_df[refund_cols].to_csv(PROCESSED_DIR / "refunds_clean.csv", index=False)

    cancel_cols = [
        "order_id", "customer_id", "store_id", "rider_id", "city",
        "created_at_ist", "was_utc", "source_system", "status", "gmv",
        "discount", "delivery_fee", "promo_code", "promised_minutes",
    ]
    cancelled_df[cancel_cols].to_csv(PROCESSED_DIR / "cancelled_orders_clean.csv", index=False)

    store_nights_out = store_nights.drop(columns=["night_date"]).rename(columns={"night_date_str": "night_date"})
    store_nights_out.to_csv(PROCESSED_DIR / "store_nights.csv", index=False)

    # Timestamp bounds summary
    audit["date_ranges_ist"] = {
        "delivered_min": delivered_df["created_at_ist"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "delivered_max": delivered_df["created_at_ist"].max().strftime("%Y-%m-%d %H:%M:%S"),
        "refund_min": refunds_df["created_at_ist"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "refund_max": refunds_df["created_at_ist"].max().strftime("%Y-%m-%d %H:%M:%S"),
        "cancelled_min": cancelled_df["created_at_ist"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "cancelled_max": cancelled_df["created_at_ist"].max().strftime("%Y-%m-%d %H:%M:%S"),
        "total_weeks": int(delivered_df["week_number"].nunique()),
        "night_delivered_all_weeks": int((delivered_df["is_night"] == 1).sum()),
        "night_delivered_pre_launch": int(((delivered_df["is_night"] == 1) & (delivered_df["is_since_launch"] == 0)).sum()),
        "non_night_store_night_orders": int(
            ((delivered_df["is_night"] == 1) & (delivered_df["night_enabled"] == 0)).sum()
        ),
        "delivered_since_launch": int((delivered_df["is_since_launch"] == 1).sum()),
    }

    (PROCESSED_DIR / "cleaning_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[Phase 2] Done! Cleaned delivered orders: {len(delivered_df):,}")
    return audit


if __name__ == "__main__":
    run_cleaning()
