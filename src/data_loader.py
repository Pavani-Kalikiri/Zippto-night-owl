"""
Centralized configuration, paths, constants, and data loaders for Zippto Night Owl.
Every script, SQL builder, dashboard, and test imports definitions from here
so business rules stay 100% consistent across the entire project.
"""

from datetime import datetime
from pathlib import Path
import json
import sqlite3
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SQL_DIR = PROJECT_ROOT / "sql"
DB_PATH = PROCESSED_DIR / "zippto_night_owl.db"

for _d in (PROCESSED_DIR, SQL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Official Business Definitions (from data/raw/questions.md)
# ---------------------------------------------------------------------------
STUDY_START_DATE = "2026-08-03"                 # Week 1 Monday (IST)
LAUNCH_TS_IST = datetime(2026, 9, 28, 0, 0, 0)  # Week 9 Monday 00:00 IST
LAUNCH_DATE_IST = "2026-09-28"
NIGHT_START_HOUR = 0                            # Inclusive: 00:00 IST
NIGHT_END_HOUR = 4                              # Exclusive: 04:00 IST (hours 0, 1, 2, 3)

CITY_CANONICAL_MAP: dict[str, str] = {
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

HOUR_BANDS = [
    (0, 3, "00-03 (Night)"),
    (4, 5, "04-05 (Early Morning)"),
    (6, 11, "06-11 (Morning)"),
    (12, 16, "12-16 (Afternoon)"),
    (17, 21, "17-21 (Evening)"),
    (22, 23, "22-23 (Late Evening)"),
]


def get_hour_band(hour: int) -> str:
    """Map an IST hour (0-23) to its human-readable hour band."""
    for start, end, label in HOUR_BANDS:
        if start <= hour <= end:
            return label
    return "Unknown"


def normalize_city(raw_city: str) -> str:
    """Trim whitespace, lowercase, and map any raw spelling to canonical city."""
    key = str(raw_city).strip().lower()
    if key not in CITY_CANONICAL_MAP:
        raise ValueError(f"Unmapped raw city spelling: {raw_city!r}")
    return CITY_CANONICAL_MAP[key]


def load_cost_sheet() -> dict:
    """Load cost_sheet.json parameters."""
    return json.loads((RAW_DIR / "cost_sheet.json").read_text(encoding="utf-8"))


def load_rider_cost_by_hour() -> pd.DataFrame:
    """Load hourly rider cost table."""
    return pd.read_csv(RAW_DIR / "cost_rider_by_hour.csv")


def load_clean_tables() -> dict[str, pd.DataFrame]:
    """Load all processed CSV tables for Python analysis and dashboard."""
    return {
        "orders_delivered": pd.read_csv(
            PROCESSED_DIR / "orders_delivered_clean.csv",
            parse_dates=["created_at_ist"],
        ),
        "refunds": pd.read_csv(
            PROCESSED_DIR / "refunds_clean.csv",
            parse_dates=["created_at_ist"],
        ),
        "cancelled": pd.read_csv(
            PROCESSED_DIR / "cancelled_orders_clean.csv",
            parse_dates=["created_at_ist"],
        ),
        "customers": pd.read_csv(
            RAW_DIR / "customers.csv",
            parse_dates=["signup_date"],
        ),
        "stores": pd.read_csv(RAW_DIR / "stores.csv"),
        "riders": pd.read_csv(RAW_DIR / "riders.csv"),
        "experiment": pd.read_csv(
            RAW_DIR / "experiment_assignment.csv",
            parse_dates=["assigned_at"],
        ),
        "store_nights": pd.read_csv(
            PROCESSED_DIR / "store_nights.csv",
            parse_dates=["night_date"],
        ),
        "rider_costs": load_rider_cost_by_hour(),
    }


def get_db_connection(read_only: bool = False) -> sqlite3.Connection:
    """Return a SQLite connection (read-only URI mode supported for AI safety)."""
    if read_only:
        uri = f"file:{DB_PATH.as_posix()}?mode=ro"
        return sqlite3.connect(uri, uri=True)
    return sqlite3.connect(DB_PATH)
