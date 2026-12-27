-- =============================================================================
-- Zippto Night Owl - Database Schema (SQLite)
-- File: sql/schema.sql
-- Purpose: Create structured analytical tables plus raw audit table.
-- =============================================================================

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS orders_raw;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS refunds;
DROP TABLE IF EXISTS cancelled_orders;
DROP TABLE IF EXISTS store_nights;
DROP TABLE IF EXISTS experiment_assignments;
DROP TABLE IF EXISTS customers;
DROP TABLE IF EXISTS stores;
DROP TABLE IF EXISTS riders;
DROP TABLE IF EXISTS cost_rider_by_hour;
DROP TABLE IF EXISTS cost_parameters;

-- Raw untouched table for data-quality auditing in SQL (Q10, Q11)
CREATE TABLE orders_raw (
    order_id           TEXT,
    customer_id        TEXT,
    store_id           TEXT,
    rider_id           TEXT,
    city               TEXT,
    created_at         TEXT,
    source_system      TEXT,
    status             TEXT,
    gmv                REAL,
    discount           REAL,
    delivery_fee       REAL,
    promo_code         TEXT,
    promised_minutes   INTEGER,
    delivered_minutes  REAL,
    is_test            TEXT
);

-- Dimensions
CREATE TABLE customers (
    customer_id   TEXT PRIMARY KEY,
    city          TEXT NOT NULL,
    signup_date   TEXT NOT NULL
);

CREATE TABLE stores (
    store_id       TEXT PRIMARY KEY,
    city           TEXT NOT NULL,
    night_enabled  INTEGER NOT NULL CHECK (night_enabled IN (0, 1))
);

CREATE TABLE riders (
    rider_id  TEXT PRIMARY KEY,
    city      TEXT NOT NULL
);

CREATE TABLE experiment_assignments (
    customer_id       TEXT PRIMARY KEY,
    experiment_group  TEXT NOT NULL CHECK (experiment_group IN ('control', 'free_delivery')),
    assigned_at       TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

-- Cost tables
CREATE TABLE cost_rider_by_hour (
    hour                  INTEGER PRIMARY KEY CHECK (hour BETWEEN 0 AND 23),
    rider_cost_per_order  REAL NOT NULL
);

CREATE TABLE cost_parameters (
    param_name   TEXT PRIMARY KEY,
    param_value  REAL NOT NULL,
    notes        TEXT
);

-- Cleaned Fact Tables
CREATE TABLE orders (
    order_id                   TEXT PRIMARY KEY,
    customer_id                TEXT NOT NULL,
    store_id                   TEXT NOT NULL,
    rider_id                   TEXT NOT NULL,
    city                       TEXT NOT NULL,
    created_at_ist             TEXT NOT NULL,
    order_date_ist             TEXT NOT NULL,
    order_hour_ist             INTEGER NOT NULL CHECK (order_hour_ist BETWEEN 0 AND 23),
    hour_band                  TEXT NOT NULL,
    day_of_week                TEXT NOT NULL,
    week_number                INTEGER NOT NULL,
    week_start_date            TEXT NOT NULL,
    is_night                   INTEGER NOT NULL CHECK (is_night IN (0, 1)),
    day_night                  TEXT NOT NULL,
    is_since_launch            INTEGER NOT NULL CHECK (is_since_launch IN (0, 1)),
    source_system              TEXT NOT NULL,
    was_utc                    INTEGER NOT NULL,
    status                     TEXT NOT NULL,
    gmv                        REAL NOT NULL,
    discount                   REAL NOT NULL,
    delivery_fee               REAL NOT NULL,
    promo_code                 TEXT,
    promised_minutes           INTEGER NOT NULL,
    delivered_minutes          REAL NOT NULL,
    is_on_time                 INTEGER NOT NULL CHECK (is_on_time IN (0, 1)),
    refund_amount              REAL NOT NULL DEFAULT 0.0,
    is_refunded                INTEGER NOT NULL DEFAULT 0,
    net_gmv                    REAL NOT NULL,
    night_enabled              INTEGER NOT NULL,
    experiment_group           TEXT NOT NULL,
    rider_cost_per_order       REAL NOT NULL,
    packaging_cost             REAL NOT NULL,
    night_store_cost_allocated REAL NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (store_id) REFERENCES stores(store_id),
    FOREIGN KEY (rider_id) REFERENCES riders(rider_id)
);

CREATE TABLE refunds (
    order_id          TEXT PRIMARY KEY,
    base_order_id     TEXT NOT NULL,
    customer_id       TEXT NOT NULL,
    store_id          TEXT NOT NULL,
    rider_id          TEXT NOT NULL,
    city              TEXT NOT NULL,
    created_at_ist    TEXT NOT NULL,
    was_utc           INTEGER NOT NULL,
    source_system     TEXT NOT NULL,
    status            TEXT NOT NULL,
    gmv               REAL NOT NULL,
    refund_amount     REAL NOT NULL,
    discount          REAL NOT NULL,
    delivery_fee      REAL NOT NULL,
    promised_minutes  INTEGER NOT NULL,
    FOREIGN KEY (base_order_id) REFERENCES orders(order_id)
);

CREATE TABLE cancelled_orders (
    order_id          TEXT PRIMARY KEY,
    customer_id       TEXT NOT NULL,
    store_id          TEXT NOT NULL,
    rider_id          TEXT NOT NULL,
    city              TEXT NOT NULL,
    created_at_ist    TEXT NOT NULL,
    was_utc           INTEGER NOT NULL,
    source_system     TEXT NOT NULL,
    status            TEXT NOT NULL,
    gmv               REAL NOT NULL,
    discount          REAL NOT NULL,
    delivery_fee      REAL NOT NULL,
    promo_code        TEXT,
    promised_minutes  INTEGER NOT NULL
);

CREATE TABLE store_nights (
    store_id          TEXT NOT NULL,
    city              TEXT NOT NULL,
    night_date        TEXT NOT NULL,
    night_order_count INTEGER NOT NULL DEFAULT 0,
    fixed_night_cost  REAL NOT NULL,
    has_zero_orders   INTEGER NOT NULL CHECK (has_zero_orders IN (0, 1)),
    PRIMARY KEY (store_id, night_date),
    FOREIGN KEY (store_id) REFERENCES stores(store_id)
);

-- Helpful analytical indexes
CREATE INDEX idx_orders_city ON orders(city);
CREATE INDEX idx_orders_date ON orders(order_date_ist);
CREATE INDEX idx_orders_launch_night ON orders(is_since_launch, is_night);
CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_orders_exp_group ON orders(experiment_group);
CREATE INDEX idx_refunds_base ON refunds(base_order_id);
CREATE INDEX idx_raw_order_id ON orders_raw(order_id);
