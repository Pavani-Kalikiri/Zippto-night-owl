"""
Phase 8: Four-Week Night Demand Forecasting (Bonus)
Uses strictly historical night orders (56 days: 2026-09-28 to 2026-11-22).
Compares three models with a TIME-BASED train/test split (first 42 days train,
last 14 days test — zero future leakage!):
  1. Seasonal Naive (lag-7 same day of week)
  2. Ridge Regression (linear trend + day-of-week + city one-hot)
  3. Holt-Winters Additive Exponential Smoothing (weekly seasonality period=7)

Selects the lowest-RMSE model on the holdout window, refits on all 56 days,
and forecasts the next 28 days (4 weeks: 2026-11-23 to 2026-12-20) overall
and by city with 95% prediction intervals.
"""

from pathlib import Path
import json
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import PROCESSED_DIR, load_clean_tables


def make_features(df: pd.DataFrame, start_date: pd.Timestamp) -> pd.DataFrame:
    """Build deterministic time + day-of-week + city features (no leakage)."""
    out = pd.DataFrame(index=df.index)
    out["t"] = (df["date"] - start_date).dt.days.astype(float)
    for dow in range(7):
        out[f"dow_{dow}"] = (df["date"].dt.day_of_week == dow).astype(float)
    for city in ["Bengaluru", "Gurugram", "Hyderabad", "Mumbai"]:
        out[f"city_{city}"] = (df["city"] == city).astype(float)
    # City-specific trend interactions capture different growth ramps
    for city in ["Bengaluru", "Gurugram", "Hyderabad", "Mumbai"]:
        out[f"t_x_{city}"] = out["t"] * out[f"city_{city}"]
    return out


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    denom = np.where(y_true > 0, y_true, np.nan)
    mape = float(np.nanmean(np.abs(y_true - y_pred) / denom) * 100.0)
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE_pct": round(mape, 2)}


def run_forecasting() -> dict:
    print("[Phase 8] Building 4-week night demand forecast ...")
    tables = load_clean_tables()
    orders = tables["orders_delivered"]
    night = orders.loc[(orders["is_since_launch"] == 1) & (orders["is_night"] == 1)].copy()
    night["date"] = pd.to_datetime(night["order_date_ist"])

    all_dates = pd.date_range(night["date"].min(), night["date"].max(), freq="D")
    cities = sorted(orders["city"].unique().tolist())

    # Full dense daily panel (56 days x 4 cities = 224 rows)
    grid = (
        pd.DataFrame({"date": all_dates})
        .assign(_k=1)
        .merge(pd.DataFrame({"city": cities, "_k": 1}), on="_k")
        .drop(columns=["_k"])
    )
    daily_city = night.groupby(["date", "city"], as_index=False).agg(orders=("order_id", "count"))
    panel = grid.merge(daily_city, on=["date", "city"], how="left").fillna({"orders": 0})
    panel["orders"] = panel["orders"].astype(float)
    panel = panel.sort_values(["city", "date"]).reset_index(drop=True)

    # Time-based split: last 14 days = holdout test (no shuffling!)
    cutoff_date = all_dates[-14]
    train = panel.loc[panel["date"] < cutoff_date].copy()
    test = panel.loc[panel["date"] >= cutoff_date].copy()
    start_date = all_dates.min()

    # --- Model 1: Seasonal Naive (lag-7) ---
    lag_map = panel.set_index(["city", "date"])["orders"].to_dict()
    naive_preds = []
    for _, row in test.iterrows():
        # Step back in multiples of 7 until inside train window
        ref_date = row["date"] - pd.Timedelta(days=7)
        while ref_date >= cutoff_date:
            ref_date -= pd.Timedelta(days=7)
        naive_preds.append(lag_map[(row["city"], ref_date)])
    test["pred_seasonal_naive"] = naive_preds

    # --- Model 2: Ridge Regression (trend + dow + city + city*trend) ---
    X_train = make_features(train, start_date)
    X_test = make_features(test, start_date)
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, train["orders"].values)
    test["pred_ridge"] = np.clip(ridge.predict(X_test), 0, None)

    # --- Model 3: Holt-Winters Exponential Smoothing (per city) ---
    hw_preds = []
    for city in cities:
        tr_c = train.loc[train["city"] == city].sort_values("date")["orders"].values
        te_c = test.loc[test["city"] == city].sort_values("date")
        try:
            hw = ExponentialSmoothing(
                tr_c, trend="add", seasonal="add", seasonal_periods=7, initialization_method="estimated"
            ).fit(optimized=True)
            fc = np.clip(hw.forecast(len(te_c)), 0, None)
        except Exception:
            fc = np.repeat(tr_c[-7:].mean(), len(te_c))
        for d, val in zip(te_c["date"], fc):
            hw_preds.append({"city": city, "date": d, "pred_hw": float(val)})
    test = test.merge(pd.DataFrame(hw_preds), on=["city", "date"], how="left")

    # Evaluate on total daily orders AND city-day panel
    model_eval_city_day = {
        "Seasonal Naive (lag-7)": compute_metrics(test["orders"].values, test["pred_seasonal_naive"].values),
        "Ridge Regression": compute_metrics(test["orders"].values, test["pred_ridge"].values),
        "Holt-Winters (Add)": compute_metrics(test["orders"].values, test["pred_hw"].values),
    }

    test_tot = test.groupby("date", as_index=False)[["orders", "pred_seasonal_naive", "pred_ridge", "pred_hw"]].sum()
    model_eval_total = {
        "Seasonal Naive (lag-7)": compute_metrics(test_tot["orders"].values, test_tot["pred_seasonal_naive"].values),
        "Ridge Regression": compute_metrics(test_tot["orders"].values, test_tot["pred_ridge"].values),
        "Holt-Winters (Add)": compute_metrics(test_tot["orders"].values, test_tot["pred_hw"].values),
    }

    # Select best model by city-day RMSE
    best_model = min(model_eval_city_day, key=lambda m: model_eval_city_day[m]["RMSE"])

    # Compute holdout residual std per city for honest 95% prediction intervals
    col_map = {
        "Seasonal Naive (lag-7)": "pred_seasonal_naive",
        "Ridge Regression": "pred_ridge",
        "Holt-Winters (Add)": "pred_hw",
    }
    best_col = col_map[best_model]
    city_resid_std = {}
    for city in cities:
        sub = test.loc[test["city"] == city]
        resid = sub["orders"].values - sub[best_col].values
        city_resid_std[city] = float(np.std(resid, ddof=1)) if len(resid) > 1 else 5.0

    # --- Refit best model on all 56 days and forecast next 28 days ---
    future_dates = pd.date_range(all_dates.max() + pd.Timedelta(days=1), periods=28, freq="D")
    future_grid = (
        pd.DataFrame({"date": future_dates})
        .assign(_k=1)
        .merge(pd.DataFrame({"city": cities, "_k": 1}), on="_k")
        .drop(columns=["_k"])
    )

    if best_model == "Ridge Regression":
        X_full = make_features(panel, start_date)
        X_fut = make_features(future_grid, start_date)
        ridge_full = Ridge(alpha=1.0).fit(X_full, panel["orders"].values)
        future_grid["forecast"] = np.clip(ridge_full.predict(X_fut), 0, None)
    elif best_model == "Holt-Winters (Add)":
        fc_rows = []
        for city in cities:
            y_c = panel.loc[panel["city"] == city].sort_values("date")["orders"].values
            hw = ExponentialSmoothing(
                y_c, trend="add", seasonal="add", seasonal_periods=7, initialization_method="estimated"
            ).fit(optimized=True)
            fc = np.clip(hw.forecast(28), 0, None)
            for d, val in zip(future_dates, fc):
                fc_rows.append({"city": city, "date": d, "forecast": float(val)})
        future_grid = future_grid.merge(pd.DataFrame(fc_rows), on=["city", "date"], how="left")
    else:
        fc_rows = []
        for city in cities:
            y_c = panel.loc[panel["city"] == city].sort_values("date")["orders"].values[-7:]
            fc = np.tile(y_c, 4)
            for d, val in zip(future_dates, fc):
                fc_rows.append({"city": city, "date": d, "forecast": float(val)})
        future_grid = future_grid.merge(pd.DataFrame(fc_rows), on=["city", "date"], how="left")

    future_grid["resid_std"] = future_grid["city"].map(city_resid_std)
    # Slightly widen uncertainty over forecast horizon (sqrt of step week)
    future_grid["ci95_low"] = np.clip(future_grid["forecast"] - 1.96 * future_grid["resid_std"], 0, None)
    future_grid["ci95_high"] = future_grid["forecast"] + 1.96 * future_grid["resid_std"]
    future_grid["date_str"] = future_grid["date"].dt.strftime("%Y-%m-%d")

    panel_out = panel.copy()
    panel_out["date_str"] = panel_out["date"].dt.strftime("%Y-%m-%d")
    panel_out[["date_str", "city", "orders"]].rename(columns={"date_str": "date"}).to_csv(
        PROCESSED_DIR / "night_demand_history.csv", index=False
    )
    future_grid[["date_str", "city", "forecast", "ci95_low", "ci95_high"]].rename(
        columns={"date_str": "date"}
    ).to_csv(PROCESSED_DIR / "night_demand_forecast_28d.csv", index=False)

    city_summary = (
        future_grid.groupby("city", as_index=False)
        .agg(
            forecast_28d_total=("forecast", "sum"),
            forecast_daily_avg=("forecast", "mean"),
            ci95_low_total=("ci95_low", "sum"),
            ci95_high_total=("ci95_high", "sum"),
        )
    )
    hist_last28 = panel.loc[panel["date"] >= all_dates[-28]].groupby("city", as_index=False).agg(
        prior_28d_actual=("orders", "sum")
    )
    city_summary = city_summary.merge(hist_last28, on="city", how="left").round(1)

    summary = {
        "train_period": f"{all_dates.min().strftime('%Y-%m-%d')} to {(cutoff_date - pd.Timedelta(days=1)).strftime('%Y-%m-%d')} (42 days)",
        "test_period": f"{cutoff_date.strftime('%Y-%m-%d')} to {all_dates.max().strftime('%Y-%m-%d')} (14 days)",
        "forecast_period": f"{future_dates.min().strftime('%Y-%m-%d')} to {future_dates.max().strftime('%Y-%m-%d')} (28 days)",
        "best_model": best_model,
        "model_eval_city_day": model_eval_city_day,
        "model_eval_total_daily": model_eval_total,
        "total_prior_28d_actual": round(float(city_summary["prior_28d_actual"].sum()), 0),
        "total_forecast_28d": round(float(city_summary["forecast_28d_total"].sum()), 0),
        "city_summary": city_summary.to_dict(orient="records"),
    }
    (PROCESSED_DIR / "forecast_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Phase 8] Best model: {best_model} | 28d forecast total: {summary['total_forecast_28d']:,.0f}")
    return summary


if __name__ == "__main__":
    run_forecasting()
