"""
Phase 9: Safe AI-Powered 'Ask the Data' Engine (Bonus)
Translates natural-language business questions into validated, READ-ONLY SQLite queries,
executes them against `data/processed/zippto_night_owl.db` in `mode=ro`, displays the
exact SQL used, and formats real database results without ever inventing numbers.

Supports:
- Optional Gemini / OpenAI API integration via environment variables (`GEMINI_API_KEY`
  or `OPENAI_API_KEY`) using stdlib `urllib` (no extra SDK required).
- Built-in deterministic semantic SQL router so the feature works 100% offline/out-of-the-box
  during demos and interviews even without an API key!
"""

from pathlib import Path
import json
import os
import re
import sys
import urllib.request
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import get_db_connection

# Strict SQL guardrails
FORBIDDEN_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)

SCHEMA_DESCRIPTION = """
Tables in SQLite:
- orders(order_id, customer_id, store_id, rider_id, city, created_at_ist, order_date_ist, order_hour_ist, hour_band, day_of_week, week_number, week_start_date, is_night, day_night, is_since_launch, gmv, discount, delivery_fee, promo_code, promised_minutes, delivered_minutes, is_on_time, refund_amount, is_refunded, net_gmv, night_enabled, experiment_group, rider_cost_per_order, packaging_cost, night_store_cost_allocated)
- store_nights(store_id, city, night_date, night_order_count, fixed_night_cost, has_zero_orders)
- experiment_assignments(customer_id, experiment_group, assigned_at)
- customers(customer_id, city, signup_date)
- stores(store_id, city, night_enabled)
- refunds(order_id, base_order_id, city, refund_amount, created_at_ist)
Definitions:
- Night: is_night = 1 (00:00 to 04:00 IST)
- Since launch: is_since_launch = 1 (>= 2026-09-28 00:00 IST)
- Net revenue = 0.22 * (gmv - discount) + delivery_fee
- Contribution margin (night) must subtract fixed_night_cost from store_nights (including zero-order store-nights).
"""

# Curated semantic intents (verified read-only SQL)
PRESET_INTENTS: list[tuple[list[str], str, str]] = [
    (
        ["loses the most", "most negative", "worst city", "losing money"],
        "City with the most negative contribution margin per night order (incl. zero-order store-nights):",
        """WITH cn AS (
    SELECT city, COUNT(*) AS night_orders,
           SUM(0.22 * (gmv - discount) + delivery_fee) AS net_revenue,
           SUM(rider_cost_per_order) AS rider_cost,
           SUM(packaging_cost) AS packaging_cost
    FROM orders
    WHERE is_since_launch = 1 AND is_night = 1
    GROUP BY city
),
sc AS (
    SELECT city, SUM(fixed_night_cost) AS fixed_store_cost
    FROM store_nights
    GROUP BY city
)
SELECT cn.city,
       cn.night_orders,
       ROUND(cn.net_revenue - cn.rider_cost - cn.packaging_cost - sc.fixed_store_cost, 2) AS total_night_cm,
       ROUND((cn.net_revenue - cn.rider_cost - cn.packaging_cost - sc.fixed_store_cost) / cn.night_orders, 2) AS cm_per_night_order
FROM cn JOIN sc ON cn.city = sc.city
ORDER BY cm_per_night_order ASC;""",
    ),
    (
        ["most profitable hour", "best hour", "profit by hour", "margin by hour"],
        "Contribution margin per order by IST hour since launch (most profitable first):",
        """SELECT order_hour_ist AS hour_ist,
       day_night,
       COUNT(*) AS orders,
       ROUND(AVG(gmv), 2) AS aov,
       ROUND(SUM(0.22 * (gmv - discount) + delivery_fee - rider_cost_per_order - packaging_cost - night_store_cost_allocated) / COUNT(*), 2) AS cm_per_order
FROM orders
WHERE is_since_launch = 1
GROUP BY order_hour_ist, day_night
ORDER BY cm_per_order DESC
LIMIT 10;""",
    ),
    (
        ["repeat", "free delivery", "experiment", "lift"],
        "Free-delivery vs. control experiment comparison (night orders, conversion, and repeat buyers):",
        """WITH night_by_cust AS (
    SELECT customer_id, COUNT(*) AS night_orders
    FROM orders
    WHERE is_since_launch = 1 AND is_night = 1
    GROUP BY customer_id
),
base AS (
    SELECT ea.experiment_group,
           ea.customer_id,
           COALESCE(nc.night_orders, 0) AS night_orders
    FROM experiment_assignments ea
    LEFT JOIN night_by_cust nc ON ea.customer_id = nc.customer_id
)
SELECT experiment_group,
       COUNT(*) AS assigned_users,
       SUM(night_orders) AS total_night_orders,
       ROUND(1.0 * SUM(night_orders) / COUNT(*), 4) AS night_orders_per_user,
       ROUND(100.0 * SUM(CASE WHEN night_orders >= 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS conversion_pct,
       ROUND(100.0 * SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_pct_all_assigned,
       ROUND(100.0 * SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) / SUM(CASE WHEN night_orders >= 1 THEN 1 ELSE 0 END), 2) AS repeat_pct_among_buyers
FROM base
GROUP BY experiment_group
ORDER BY experiment_group DESC;""",
    ),
    (
        ["average night order value", "night aov", "order value"],
        "Average Order Value (GMV) for Night vs. Day orders since launch:",
        """SELECT day_night,
       COUNT(*) AS orders,
       ROUND(AVG(gmv), 2) AS avg_order_value_gmv,
       ROUND(AVG(discount), 2) AS avg_discount,
       ROUND(AVG(delivery_fee), 2) AS avg_delivery_fee
FROM orders
WHERE is_since_launch = 1
GROUP BY day_night
ORDER BY day_night DESC;""",
    ),
    (
        ["highest night demand", "most night orders", "top night city"],
        "Cities ranked by night order demand since launch:",
        """SELECT city,
       COUNT(*) AS night_orders,
       ROUND(SUM(gmv), 2) AS night_gmv,
       ROUND(SUM(net_gmv), 2) AS night_net_gmv,
       ROUND(100.0 * SUM(is_on_time) / COUNT(*), 2) AS on_time_pct
FROM orders
WHERE is_since_launch = 1 AND is_night = 1
GROUP BY city
ORDER BY night_orders DESC;""",
    ),
    (
        ["also ordering during daytime", "daytime", "overlap", "cross-sell"],
        "Overlap between night-order customers and daytime-order customers since launch:",
        """WITH flags AS (
    SELECT customer_id,
           MAX(CASE WHEN is_night = 1 THEN 1 ELSE 0 END) AS has_night,
           MAX(CASE WHEN is_night = 0 THEN 1 ELSE 0 END) AS has_day
    FROM orders
    WHERE is_since_launch = 1
    GROUP BY customer_id
)
SELECT SUM(has_night) AS night_customers,
       SUM(CASE WHEN has_night = 1 AND has_day = 1 THEN 1 ELSE 0 END) AS also_ordered_daytime,
       ROUND(100.0 * SUM(CASE WHEN has_night = 1 AND has_day = 1 THEN 1 ELSE 0 END) / SUM(has_night), 2) AS pct_also_daytime
FROM flags;""",
    ),
    (
        ["refund", "returns"],
        "Refund rate and refunded GMV for Night vs. Day orders since launch:",
        """SELECT day_night,
       COUNT(*) AS orders,
       SUM(is_refunded) AS refunded_orders,
       ROUND(SUM(gmv), 2) AS gross_gmv,
       ROUND(SUM(refund_amount), 2) AS refunded_gmv,
       ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 2) AS refund_rate_pct
FROM orders
WHERE is_since_launch = 1
GROUP BY day_night
ORDER BY day_night DESC;""",
    ),
    (
        ["on-time", "sla", "late", "delivery time"],
        "On-time delivery % and average delivery minutes for Night vs. Day since launch:",
        """SELECT day_night,
       city,
       COUNT(*) AS orders,
       ROUND(100.0 * SUM(is_on_time) / COUNT(*), 2) AS on_time_pct,
       ROUND(AVG(promised_minutes), 2) AS avg_promised_min,
       ROUND(AVG(delivered_minutes), 2) AS avg_delivered_min
FROM orders
WHERE is_since_launch = 1
GROUP BY day_night, city
ORDER BY day_night DESC, on_time_pct ASC;""",
    ),
    (
        ["store", "zero order", "zero-order", "fixed cost"],
        "Night store operating cost summary including zero-order store-nights:",
        """SELECT city,
       COUNT(*) AS total_store_nights,
       SUM(has_zero_orders) AS zero_order_store_nights,
       ROUND(SUM(fixed_night_cost), 2) AS total_fixed_store_cost_inr,
       ROUND(SUM(CASE WHEN has_zero_orders = 1 THEN fixed_night_cost ELSE 0 END), 2) AS zero_order_cost_inr,
       ROUND(AVG(night_order_count), 2) AS avg_orders_per_store_night
FROM store_nights
GROUP BY city
ORDER BY zero_order_store_nights DESC;""",
    ),
]


def validate_read_only_sql(sql: str) -> tuple[bool, str]:
    """
    Strictly validate generated SQL before execution:
    - Non-empty string
    - Single statement (no embedded semicolon chaining)
    - Must begin with SELECT or WITH
    - Must contain ZERO forbidden DDL/DML/PRAGMA keywords
    - Strips SQL comments first to prevent obfuscation
    """
    if not sql or not sql.strip():
        return False, "Empty SQL query."
    # Remove single-line and block comments
    cleaned = re.sub(r"--.*?$", "", sql, flags=re.MULTILINE)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL).strip()
    # Allow a single trailing semicolon only
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        return False, "Multiple SQL statements are blocked."
    if not re.match(r"^(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
        return False, "Only read-only SELECT / WITH queries are permitted."
    m = FORBIDDEN_KEYWORDS.search(cleaned)
    if m:
        return False, f"Forbidden SQL keyword detected: {m.group(1).upper()}"
    return True, cleaned


def _call_llm_for_sql(question: str) -> tuple[str | None, str]:
    """Optional external LLM call if GEMINI_API_KEY or OPENAI_API_KEY is set."""
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        prompt = (
            f"Write ONE read-only SQLite SELECT/WITH query to answer: {question!r}. "
            f"Return ONLY raw SQL with no markdown.\n{SCHEMA_DESCRIPTION}"
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}"
        payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        text = re.sub(r"^```sql\s*|^```\s*|```$", "", text.strip(), flags=re.IGNORECASE | re.MULTILINE).strip()
        return text, "Gemini API"

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        prompt = (
            f"Write ONE read-only SQLite SELECT/WITH query to answer: {question!r}. "
            f"Return ONLY raw SQL with no markdown.\n{SCHEMA_DESCRIPTION}"
        )
        url = "https://api.openai.com/v1/chat/completions"
        payload = json.dumps({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {openai_key}"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        text = re.sub(r"^```sql\s*|^```\s*|```$", "", text.strip(), flags=re.IGNORECASE | re.MULTILINE).strip()
        return text, "OpenAI API"

    return None, "Built-in Semantic SQL Router"


def ask_the_data(question: str, use_llm: bool = True) -> dict:
    """
    Answer a natural-language question using validated read-only SQL against SQLite.
    Returns dict with keys: question, source, explanation, sql, valid, error, df.
    """
    q_low = question.strip().lower()
    sql = None
    explanation = ""
    source = "Built-in Semantic SQL Router"

    # 1. Optional live LLM path (only if key configured)
    if use_llm and (os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")):
        try:
            sql, source = _call_llm_for_sql(question)
            explanation = f"Generated via {source} and validated as read-only SQL."
        except Exception as exc:
            explanation = f"LLM fallback triggered ({exc}); using built-in semantic SQL router."

    # 2. Deterministic verified SQL fallback
    if not sql:
        for keywords, desc, preset_sql in PRESET_INTENTS:
            if any(k in q_low for k in keywords):
                sql = preset_sql
                explanation = desc
                break

    if not sql:
        # Safe default overview query if question is open-ended
        sql = """SELECT day_night,
       COUNT(*) AS orders,
       ROUND(SUM(gmv), 2) AS gmv,
       ROUND(AVG(gmv), 2) AS aov,
       ROUND(100.0 * SUM(is_on_time) / COUNT(*), 2) AS on_time_pct,
       ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 2) AS refund_rate_pct
FROM orders
WHERE is_since_launch = 1
GROUP BY day_night
ORDER BY day_night DESC;"""
        explanation = "Question did not match a specific intent; showing overall Night vs. Day summary since launch:"

    is_valid, result_or_err = validate_read_only_sql(sql)
    if not is_valid:
        return {
            "question": question,
            "source": source,
            "explanation": "Query blocked by safety guardrails.",
            "sql": sql,
            "valid": False,
            "error": result_or_err,
            "df": pd.DataFrame(),
        }

    # Execute strictly in SQLite read-only mode (`mode=ro`)
    try:
        with get_db_connection(read_only=True) as conn:
            df = pd.read_sql_query(result_or_err, conn)
        return {
            "question": question,
            "source": source,
            "explanation": explanation,
            "sql": result_or_err,
            "valid": True,
            "error": None,
            "df": df,
        }
    except Exception as exc:
        return {
            "question": question,
            "source": source,
            "explanation": "SQL execution error.",
            "sql": result_or_err,
            "valid": False,
            "error": str(exc),
            "df": pd.DataFrame(),
        }


if __name__ == "__main__":
    sample_qs = [
        "Which city loses the most money at night?",
        "What is the most profitable hour?",
        "Does free delivery increase repeat orders?",
        "What is the average night order value?",
        "Which city has the highest night demand?",
        "Are night customers also ordering during daytime?",
    ]
    for q in sample_qs:
        res = ask_the_data(q, use_llm=False)
        print(f"\nQ: {q}\n   Valid: {res['valid']} | Source: {res['source']}\n   {res['df'].to_string(index=False)}")
