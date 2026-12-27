"""
Phase 1: Dataset Exploration & Initial Data Profiling
Project: Zippto Night Owl – Are Late-Night Orders Making or Losing Money?

Uses only the Python standard library so it runs immediately with zero
extra package installations. Reads raw files from data/raw/ WITHOUT
modifying them, and prints + saves a detailed profiling report.
"""

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import csv
import json
import re
import statistics

# ---------------------------------------------------------------------------
# 1. Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


# ---------------------------------------------------------------------------
# 2. Helper functions
# ---------------------------------------------------------------------------
def is_missing(value: str | None) -> bool:
    """Return True if a CSV cell is None, empty, or whitespace-only."""
    return value is None or value.strip() == "" or value.strip().lower() in {"null", "none", "nan"}


def infer_column_type(values: list[str], sample_limit: int = 50000) -> str:
    """Infer a simple readable type for a list of non-missing string values."""
    non_missing = [v.strip() for v in values if not is_missing(v)]
    if not non_missing:
        return "all_missing"
    sample = non_missing[:sample_limit]
    lower_set = {v.lower() for v in sample}
    if lower_set.issubset({"true", "false"}):
        return "boolean"

    int_ok = True
    float_ok = True
    iso_date_ok = True
    ts_ok = True
    for v in sample:
        if int_ok:
            try:
                int(v)
            except ValueError:
                int_ok = False
        if float_ok:
            try:
                float(v)
            except ValueError:
                float_ok = False
        if iso_date_ok and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            iso_date_ok = False
        if ts_ok and not re.fullmatch(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}Z?", v):
            ts_ok = False

    if int_ok:
        return "integer"
    if float_ok:
        return "float"
    if iso_date_ok:
        return "date (YYYY-MM-DD)"
    if ts_ok:
        return "timestamp (mixed/ISO)"
    return "string"


def classify_timestamp_format(ts: str) -> str:
    """Bucket a timestamp string by its observed format."""
    if is_missing(ts):
        return "MISSING"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", ts):
        return "ISO UTC (YYYY-MM-DDTHH:MM:SSZ)"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", ts):
        return "Naive (YYYY-MM-DD HH:MM:SS)"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", ts):
        return "ISO Naive (YYYY-MM-DDTHH:MM:SS)"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", ts):
        return "Date only (YYYY-MM-DD)"
    return f"OTHER ({ts})"


def load_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a UTF-8 CSV file into header list + list of row dicts."""
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def format_num_stats(values: list[float]) -> str:
    """Return min, mean, median, max, and negative/zero counts."""
    if not values:
        return "no numeric values"
    neg = sum(1 for v in values if v < 0)
    zero = sum(1 for v in values if v == 0)
    return (
        f"min={min(values):,.2f}, median={statistics.median(values):,.2f}, "
        f"mean={statistics.mean(values):,.2f}, max={max(values):,.2f}, "
        f"zeros={zero:,}, negatives={neg:,}"
    )


def profile_dimension_csv(filename: str, pk_col: str) -> tuple[list[str], dict[str, set[str]], list[str]]:
    """Profile a small/medium CSV file and return markdown lines + key sets."""
    path = RAW_DIR / filename
    cols, rows = load_csv_rows(path)
    exact_dupe_rows = len(rows) - len({tuple(r[c] for c in cols) for r in rows})
    pk_counts = Counter(r[pk_col] for r in rows)
    dupe_pk_rows = sum(cnt - 1 for cnt in pk_counts.values() if cnt > 1)

    lines = [
        f"### `{filename}`",
        f"- **Rows:** {len(rows):,}",
        f"- **Columns ({len(cols)}):** `{', '.join(cols)}`",
        f"- **Exact duplicate rows:** {exact_dupe_rows:,}",
        f"- **Duplicate `{pk_col}` rows:** {dupe_pk_rows:,} (unique `{pk_col}`: {len(pk_counts):,})",
        "",
        "| Column | Inferred Type | Missing | Unique | Sample Values |",
        "| :--- | :--- | ---: | ---: | :--- |",
    ]
    for c in cols:
        vals = [r[c] for r in rows]
        missing = sum(1 for v in vals if is_missing(v))
        uniq = len({v for v in vals if not is_missing(v)})
        inferred = infer_column_type(vals)
        samples = sorted({v for v in vals if not is_missing(v)})[:4]
        sample_str = ", ".join(repr(s) for s in samples)
        lines.append(f"| `{c}` | {inferred} | {missing:,} | {uniq:,} | {sample_str} |")

    lines.append("")
    # Extra breakdowns for specific tables
    if filename == "customers.csv":
        city_counts = Counter(r["city"] for r in rows)
        dates = [r["signup_date"] for r in rows if not is_missing(r["signup_date"])]
        lines.append(f"- **Cities:** {dict(city_counts.most_common())}")
        lines.append(f"- **Signup date range:** `{min(dates)}` to `{max(dates)}`")
    elif filename == "stores.csv":
        combo = Counter((r["city"], r["night_enabled"]) for r in rows)
        lines.append(f"- **Stores by (city, night_enabled):** {dict(sorted(combo.items()))}")
        lines.append(f"- **Total night-enabled stores:** {sum(1 for r in rows if r['night_enabled'].lower() == 'true')}")
    elif filename == "riders.csv":
        city_counts = Counter(r["city"] for r in rows)
        lines.append(f"- **Riders by city:** {dict(city_counts.most_common())}")
    elif filename == "experiment_assignment.csv":
        grp_counts = Counter(r["experiment_group"] for r in rows)
        assigned_dates = Counter(r["assigned_at"] for r in rows)
        lines.append(f"- **Experiment groups:** {dict(grp_counts.most_common())}")
        lines.append(f"- **Assigned dates:** {dict(assigned_dates.most_common())}")
    elif filename == "cost_rider_by_hour.csv":
        cost_counts = Counter(float(r["rider_cost_per_order"]) for r in rows)
        lines.append(f"- **Rider cost tiers (INR/order -> # hours):** {dict(sorted(cost_counts.items()))}")

    lines.append("")
    return lines, {pk_col: set(pk_counts.keys())}, rows


# ---------------------------------------------------------------------------
# 3. Main profiling routine
# ---------------------------------------------------------------------------
def main() -> None:
    md: list[str] = [
        "# Zippto Night Owl – Phase 1: Initial Data Profiling Report",
        "",
        f"Generated on: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"Raw directory: `{RAW_DIR}`",
        "",
    ]

    # --- File inventory ---
    files = sorted(p for p in RAW_DIR.iterdir() if p.is_file())
    md += [
        "## 1. File Inventory",
        "",
        f"Total files found in `data/raw/`: **{len(files)}**",
        "",
        "| File | Extension | Size (bytes) | Size (readable) |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for p in files:
        sz = p.stat().st_size
        readable = f"{sz / (1024*1024):.2f} MB" if sz >= 1024 * 1024 else f"{sz / 1024:.2f} KB" if sz >= 1024 else f"{sz} B"
        md.append(f"| `{p.name}` | `{p.suffix}` | {sz:,} | {readable} |")
    md.append("")

    # --- Cost sheet JSON ---
    cost_sheet = json.loads((RAW_DIR / "cost_sheet.json").read_text(encoding="utf-8"))
    md += [
        "## 2. Cost Sheet Structure (`cost_sheet.json`)",
        "",
        "```json",
        json.dumps(cost_sheet, indent=2),
        "```",
        "",
    ]

    # --- Dimension tables ---
    md.append("## 3. Dimension & Reference Tables")
    md.append("")

    cust_lines, cust_keys, cust_rows = profile_dimension_csv("customers.csv", "customer_id")
    store_lines, store_keys, store_rows = profile_dimension_csv("stores.csv", "store_id")
    rider_lines, rider_keys, rider_rows = profile_dimension_csv("riders.csv", "rider_id")
    exp_lines, exp_keys, exp_rows = profile_dimension_csv("experiment_assignment.csv", "customer_id")
    rcost_lines, _, _ = profile_dimension_csv("cost_rider_by_hour.csv", "hour")

    md += cust_lines + store_lines + rider_lines + exp_lines + rcost_lines

    # Check customer <-> experiment alignment
    cust_ids = cust_keys["customer_id"]
    exp_ids = exp_keys["customer_id"]
    md += [
        "### Customer vs. Experiment Assignment Alignment",
        f"- Customers in `customers.csv` NOT in `experiment_assignment.csv`: **{len(cust_ids - exp_ids):,}**",
        f"- Customers in `experiment_assignment.csv` NOT in `customers.csv`: **{len(exp_ids - cust_ids):,}**",
        "",
    ]

    # --- Orders table (streaming single pass over 340k rows) ---
    orders_path = RAW_DIR / "orders.csv"
    md.append("## 4. Fact Table Profile: `orders.csv`")
    md.append("")

    with orders_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        cols = list(reader.fieldnames or [])

        row_count = 0
        missing_counts = Counter()
        seen_full_rows: set[tuple[str, ...]] = set()
        exact_dupe_count = 0
        exact_dupe_by_status = Counter()
        exact_dupe_by_is_test = Counter()

        order_id_counts = Counter()
        city_counts = Counter()
        status_counts = Counter()
        source_counts = Counter()
        is_test_counts = Counter()
        promo_counts = Counter()
        promised_counts = Counter()
        delivery_fee_counts = Counter()
        ts_format_counts = Counter()
        ts_fmt_by_source = Counter()
        ts_fmt_by_status = Counter()
        utc_by_source = Counter()
        utc_by_status = Counter()

        # Numeric buckets
        num_cols = ["gmv", "discount", "delivery_fee", "promised_minutes", "delivered_minutes"]
        num_values: dict[str, list[float]] = {c: [] for c in num_cols}
        num_parse_errors = Counter()

        # Timestamp min/max (naive raw strings)
        raw_ts_min = None
        raw_ts_max = None
        utc_ts_min = None
        utc_ts_max = None
        naive_ts_min = None
        naive_ts_max = None

        # Foreign keys observed
        ord_cust_ids: set[str] = set()
        ord_store_ids: set[str] = set()
        ord_rider_ids: set[str] = set()

        # Sample rows & special counts
        refund_id_suffix_count = 0
        neg_gmv_count = 0
        zero_gmv_count = 0
        sample_values: dict[str, list[str]] = {c: [] for c in cols}
        test_rows_by_status = Counter()
        status_by_neg_gmv = Counter()
        missing_delivered_by_status = Counter()
        rider_missing_or_blank = 0
        delivered_neg_or_zero = 0
        city_mismatch_with_store = 0
        store_city_map = {r["store_id"]: r["city"] for r in store_rows}
        city_canonical_map = {
            "bengaluru": "Bengaluru",
            "bangalore": "Bengaluru",
            "blr": "Bengaluru",
            "mumbai": "Mumbai",
            "bombay": "Mumbai",
            "mum": "Mumbai",
            "gurugram": "Gurugram",
            "gurgaon": "Gurugram",
            "ggn": "Gurugram",
            "hyderabad": "Hyderabad",
            "hyd": "Hyderabad",
        }
        unmapped_cities = Counter()
        dupe_order_id_examples: dict[str, list[dict[str, str]]] = defaultdict(list)

        # First pass: collect everything
        for row in reader:
            row_count += 1
            row_tuple = tuple(row[c] for c in cols)
            is_exact_dupe = row_tuple in seen_full_rows
            if is_exact_dupe:
                exact_dupe_count += 1
                exact_dupe_by_status[row["status"]] += 1
                exact_dupe_by_is_test[row["is_test"]] += 1
            else:
                seen_full_rows.add(row_tuple)

            for c in cols:
                v = row[c]
                if is_missing(v):
                    missing_counts[c] += 1
                elif len(sample_values[c]) < 4 and v not in sample_values[c]:
                    sample_values[c].append(v)

            oid = row["order_id"]
            order_id_counts[oid] += 1
            if oid.endswith("-R"):
                refund_id_suffix_count += 1

            city = row["city"]
            city_counts[city] += 1
            norm_city = city_canonical_map.get(city.strip().lower())
            if norm_city is None:
                unmapped_cities[city] += 1
            elif row["store_id"] in store_city_map and norm_city != store_city_map[row["store_id"]]:
                city_mismatch_with_store += 1

            st = row["status"]
            status_counts[st] += 1
            src = row["source_system"]
            source_counts[src] += 1
            it = row["is_test"]
            is_test_counts[it] += 1
            if it.strip().lower() == "true":
                test_rows_by_status[st] += 1

            promo_counts[row["promo_code"] if not is_missing(row["promo_code"]) else "<EMPTY>"] += 1
            promised_counts[row["promised_minutes"]] += 1
            delivery_fee_counts[row["delivery_fee"]] += 1

            ts = row["created_at"]
            fmt = classify_timestamp_format(ts)
            ts_format_counts[fmt] += 1
            ts_fmt_by_source[(src, fmt)] += 1
            ts_fmt_by_status[(st, fmt)] += 1
            if ts.endswith("Z"):
                utc_by_source[src] += 1
                utc_by_status[st] += 1
                if utc_ts_min is None or ts < utc_ts_min:
                    utc_ts_min = ts
                if utc_ts_max is None or ts > utc_ts_max:
                    utc_ts_max = ts
            elif not is_missing(ts):
                if naive_ts_min is None or ts < naive_ts_min:
                    naive_ts_min = ts
                if naive_ts_max is None or ts > naive_ts_max:
                    naive_ts_max = ts
            if not is_missing(ts):
                if raw_ts_min is None or ts < raw_ts_min:
                    raw_ts_min = ts
                if raw_ts_max is None or ts > raw_ts_max:
                    raw_ts_max = ts

            ord_cust_ids.add(row["customer_id"])
            ord_store_ids.add(row["store_id"])
            if is_missing(row["rider_id"]):
                rider_missing_or_blank += 1
            else:
                ord_rider_ids.add(row["rider_id"])

            if is_missing(row["delivered_minutes"]):
                missing_delivered_by_status[st] += 1

            for nc in num_cols:
                v = row[nc]
                if not is_missing(v):
                    try:
                        fv = float(v)
                        num_values[nc].append(fv)
                        if nc == "gmv":
                            if fv < 0:
                                neg_gmv_count += 1
                                status_by_neg_gmv[st] += 1
                            elif fv == 0:
                                zero_gmv_count += 1
                        if nc == "delivered_minutes" and fv <= 0:
                            delivered_neg_or_zero += 1
                    except ValueError:
                        num_parse_errors[nc] += 1

    # Check duplicate order_ids that are NOT exact full-row duplicates
    dupe_oid_total_extra_rows = sum(c - 1 for c in order_id_counts.values() if c > 1)
    non_exact_dupe_oid_rows = dupe_oid_total_extra_rows - exact_dupe_count

    # Check refund base order IDs matching delivered order IDs
    refund_oids = [oid for oid in order_id_counts if oid.endswith("-R")]
    orphan_refund_base = sum(1 for roid in refund_oids if roid[:-2] not in order_id_counts)

    # Second quick pass to collect up to 5 duplicate order_id examples where rows differ
    diff_dupe_oids = set()
    if non_exact_dupe_oid_rows > 0:
        seen_by_oid: dict[str, tuple[str, ...]] = {}
        with orders_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                oid = row["order_id"]
                if order_id_counts[oid] > 1:
                    rt = tuple(row[c] for c in cols)
                    if oid not in seen_by_oid:
                        seen_by_oid[oid] = rt
                    elif seen_by_oid[oid] != rt and len(diff_dupe_oids) < 5:
                        diff_dupe_oids.add(oid)
                        dupe_order_id_examples[oid].append(dict(zip(cols, seen_by_oid[oid])))
                        dupe_order_id_examples[oid].append(row)

    md += [
        f"- **Total raw rows:** {row_count:,}",
        f"- **Columns ({len(cols)}):** `{', '.join(cols)}`",
        f"- **Unique `order_id` values:** {len(order_id_counts):,}",
        f"- **Exact duplicate rows (all 15 columns identical):** {exact_dupe_count:,}",
        f"  - Exact duplicates by `status`: {dict(exact_dupe_by_status.most_common())}",
        f"  - Exact duplicates by `is_test`: {dict(exact_dupe_by_is_test.most_common())}",
        f"- **Extra rows with duplicate `order_id`:** {dupe_oid_total_extra_rows:,}",
        f"- **Non-exact duplicate `order_id` rows (same `order_id`, different column values):** {non_exact_dupe_oid_rows:,}",
        f"- **Rows with `order_id` ending in `-R` (unique IDs):** {len(refund_oids):,} (total rows: {refund_id_suffix_count:,})",
        f"- **Orphan `-R` refunds (base `order_id` not found):** {orphan_refund_base:,}",
        f"- **Rows with negative GMV (`gmv < 0`):** {neg_gmv_count:,} (by status: {dict(status_by_neg_gmv.most_common())})",
        f"- **Rows with zero GMV (`gmv == 0`):** {zero_gmv_count:,}",
        f"- **Rows with `delivered_minutes <= 0`:** {delivered_neg_or_zero:,}",
        f"- **Rows where mapped city != store city:** {city_mismatch_with_store:,}",
        "",
        "### Missing Values & Column Overview (`orders.csv`)",
        "",
        "| Column | Missing Count | Missing % | Numeric Stats / Notes | Sample Values |",
        "| :--- | ---: | ---: | :--- | :--- |",
    ]
    for c in cols:
        mc = missing_counts[c]
        mp = (mc / row_count * 100) if row_count else 0.0
        note = format_num_stats(num_values[c]) if c in num_cols else f"parse_errs=0"
        if c in num_cols and num_parse_errors[c]:
            note += f" (parse_errors={num_parse_errors[c]})"
        samples = ", ".join(repr(s) for s in sample_values[c])
        md.append(f"| `{c}` | {mc:,} | {mp:.2f}% | {note} | {samples} |")
    md.append("")

    md += [
        f"- **Missing `delivered_minutes` by status:** {dict(missing_delivered_by_status.most_common())}",
        "",
        "### City Spellings (raw `city` column)",
        "",
        "| Raw City Value | Exact String (`repr`) | Row Count | % of Raw Rows |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for cval, cnt in city_counts.most_common():
        md.append(f"| {cval} | `{cval!r}` | {cnt:,} | {cnt / row_count * 100:.2f}% |")
    md.append("")
    if unmapped_cities:
        md.append(f"- **Unmapped raw city strings:** {dict(unmapped_cities.most_common())}")
    else:
        md.append("- **Unmapped raw city strings:** None (all map cleanly to the 4 cities)")
    md.append("")

    md += [
        "### Order Statuses, Source Systems, Test Flag, Promos, Fees & Promised Minutes",
        "",
        f"- **`status`:** {dict(status_counts.most_common())}",
        f"- **`source_system`:** {dict(source_counts.most_common())}",
        f"- **`is_test`:** {dict(is_test_counts.most_common())}",
        f"- **`is_test == True` by `status`:** {dict(test_rows_by_status.most_common())}",
        f"- **`promo_code`:** {dict(promo_counts.most_common())}",
        f"- **`promised_minutes`:** {dict(promised_counts.most_common())}",
        f"- **`delivery_fee`:** {dict(delivery_fee_counts.most_common())}",
        "",
        "### Timestamp Formats & UTC Check",
        "",
        f"- **Format counts:** {dict(ts_format_counts.most_common())}",
        f"- **Format by `source_system`:** {dict(ts_fmt_by_source.most_common())}",
        f"- **Format by `status`:** {dict(ts_fmt_by_status.most_common())}",
        f"- **UTC (`Z`) rows by `source_system`:** {dict(utc_by_source.most_common())}",
        f"- **UTC (`Z`) rows by `status`:** {dict(utc_by_status.most_common())}",
        f"- **Raw timestamp min/max (lexicographic):** `{raw_ts_min}` to `{raw_ts_max}`",
        f"- **UTC (`Z`) timestamp min/max:** `{utc_ts_min}` to `{utc_ts_max}`",
        f"- **Naive (IST) timestamp min/max:** `{naive_ts_min}` to `{naive_ts_max}`",
        "",
        "### Referential Integrity Check (`orders.csv` vs Dimension Tables)",
        "",
        f"- **Unique `customer_id` in orders:** {len(ord_cust_ids):,} (orphans not in `customers.csv`: **{len(ord_cust_ids - cust_ids):,}**)",
        f"- **Unique `store_id` in orders:** {len(ord_store_ids):,} (orphans not in `stores.csv`: **{len(ord_store_ids - store_keys['store_id']):,}**)",
        f"- **Unique `rider_id` in orders:** {len(ord_rider_ids):,} (orphans not in `riders.csv`: **{len(ord_rider_ids - rider_keys['rider_id']):,}**)",
        f"- **Blank `rider_id` rows:** {rider_missing_or_blank:,}",
        "",
    ]

    if diff_dupe_oids:
        md.append("### Sample Non-Exact Duplicate `order_id` Pairs")
        md.append("")
        for oid in sorted(diff_dupe_oids):
            md.append(f"- `{oid}`:")
            for ex in dupe_order_id_examples[oid]:
                md.append(f"  - `{ex}`")
        md.append("")

    # --- Print profiling output ---
    report_text = "\n".join(md)
    print(report_text)


if __name__ == "__main__":
    main()
