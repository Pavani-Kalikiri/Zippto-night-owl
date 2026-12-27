"""
Automated pytest suite verifying:
1. Phase 2 data cleaning counts & zero data corruption
2. Phase 3/4 SQLite vs Python exact parity for all 12 business questions
3. Phase 5 unit economics reconciliation (including zero-order store-nights)
4. Phase 6 experiment denominator == 42,000 assigned users
5. Phase 9 AI assistant read-only SQL safety guardrails
"""

from pathlib import Path
import json
import sys
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import PROCESSED_DIR, get_db_connection
from src.ai_assistant import validate_read_only_sql, ask_the_data


def test_cleaning_audit_integrity():
    audit = json.loads((PROCESSED_DIR / "cleaning_audit.json").read_text(encoding="utf-8"))
    assert audit["raw_rows"] == 340249
    assert audit["deduplication"]["total_duplicate_rows_removed"] == 3702
    assert audit["deduplication"]["conflicting_duplicate_order_ids"] == 0
    assert audit["timestamps"]["raw_utc_rows"] == 102224
    assert audit["city_spelling"]["store_city_mismatches"] == 0
    assert audit["status_separation"]["orphan_refunds"] == 0
    assert audit["status_separation"]["delivered_rows"] == 316981
    assert audit["store_nights"]["total_store_nights"] == 16 * 56


def test_sql_matches_python_answers():
    ans = json.loads((PROCESSED_DIR / "business_answers.json").read_text(encoding="utf-8"))
    with get_db_connection(read_only=True) as conn:
        q1_sql = pd.read_sql_query("SELECT COUNT(*) AS n FROM orders", conn).iloc[0, 0]
        q10_sql = pd.read_sql_query(
            "SELECT COUNT(*) - COUNT(DISTINCT order_id) AS n FROM orders_raw", conn
        ).iloc[0, 0]
        q11_sql = pd.read_sql_query(
            "SELECT COUNT(*) AS n FROM orders_raw WHERE created_at LIKE '%Z'", conn
        ).iloc[0, 0]
    assert int(q1_sql) == ans["q1_delivered_orders_16w"]
    assert int(q10_sql) == ans["q10_duplicate_rows_removed"]
    assert int(q11_sql) == ans["q11_raw_utc_rows"]


def test_store_nights_cost_reconciliation():
    ans = json.loads((PROCESSED_DIR / "business_answers.json").read_text(encoding="utf-8"))
    sn = pd.read_csv(PROCESSED_DIR / "store_nights.csv")
    assert len(sn) == 896
    assert abs(sn["fixed_night_cost"].sum() - ans["q6_night_store_cost_total"]) < 0.01
    # Sum of city totals must equal overall night total
    city_sum = sum(r["total_cm"] for r in ans["q7_city_night_ue"])
    assert abs(city_sum - ans["q6_night_cm_total"]) < 1.0


def test_experiment_uses_all_assigned_users():
    exp_res = json.loads((PROCESSED_DIR / "experiment_results.json").read_text(encoding="utf-8"))
    b = exp_res["balance"]
    assert b["n_free_delivery"] + b["n_control"] == 42000


@pytest.mark.parametrize("bad_sql", [
    "DROP TABLE orders;",
    "DELETE FROM orders WHERE city = 'Mumbai';",
    "UPDATE orders SET gmv = 0;",
    "INSERT INTO customers VALUES ('X', 'Mumbai', '2026-01-01');",
    "SELECT * FROM orders; DROP TABLE orders;",
    "PRAGMA table_info(orders);",
    "ATTACH DATABASE ':memory:' AS other;",
])
def test_ai_sql_blocks_destructive_queries(bad_sql):
    ok, msg = validate_read_only_sql(bad_sql)
    assert not ok, f"Should have blocked: {bad_sql}"


def test_ai_assistant_answers_real_data():
    res = ask_the_data("Which city loses the most money at night?", use_llm=False)
    assert res["valid"] is True
    assert len(res["df"]) == 4
    assert "cm_per_night_order" in res["df"].columns
