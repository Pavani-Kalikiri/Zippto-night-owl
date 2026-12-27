"""
Phase 6: Free-Delivery A/B Experiment Analysis (Mandatory M4)
Compares `free_delivery` vs `control` using ALL 42,000 assigned users as the denominator
(never only buyers!), checks randomization balance (SRM, city, signup cohort, pre-launch
behavior), runs appropriate statistical tests with 95% CIs and effect sizes, and checks
for novelty effects across Weeks 9 to 16.
"""

from pathlib import Path
import json
import math
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import PROCESSED_DIR, load_clean_tables, load_cost_sheet


def two_prop_ztest(x1: int, n1: int, x2: int, n2: int) -> dict:
    """Two-sided two-proportion z-test + 95% Wald CI for (p1 - p2) + Cohen's h."""
    p1 = x1 / n1
    p2 = x2 / n2
    p_pool = (x1 + x2) / (n1 + n2)
    se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se_pool if se_pool > 0 else 0.0
    pval = 2 * (1 - stats.norm.cdf(abs(z)))
    se_unpool = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    ci_low = (p1 - p2) - 1.96 * se_unpool
    ci_high = (p1 - p2) + 1.96 * se_unpool
    cohen_h = 2 * (math.asin(math.sqrt(p1)) - math.asin(math.sqrt(p2)))
    rel_lift = (p1 - p2) / p2 * 100.0 if p2 > 0 else float("nan")
    return {
        "free_delivery": float(p1),
        "control": float(p2),
        "abs_diff": float(p1 - p2),
        "rel_lift_pct": float(rel_lift),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "stat": float(z),
        "test": "two_proportion_z_test",
        "p_value": float(pval),
        "effect_size": float(cohen_h),
        "effect_metric": "cohens_h",
    }


def welch_ttest_summary(a: np.ndarray, b: np.ndarray) -> dict:
    """Welch's unequal-variance t-test + 95% CI for mean(a) - mean(b) + Cohen's d."""
    m1, m2 = float(np.mean(a)), float(np.mean(b))
    v1, v2 = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    n1, n2 = len(a), len(b)
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se == 0:
        return {
            "free_delivery": m1,
            "control": m2,
            "abs_diff": m1 - m2,
            "rel_lift_pct": float((m1 - m2) / m2 * 100.0) if m2 != 0 else float("nan"),
            "ci95_low": m1 - m2,
            "ci95_high": m1 - m2,
            "stat": float("inf") if m1 != m2 else 0.0,
            "test": "exact_constant_difference",
            "p_value": 0.0 if m1 != m2 else 1.0,
            "effect_size": float("nan"),
            "effect_metric": "constant",
        }
    t_stat, pval = stats.ttest_ind(a, b, equal_var=False)
    # Welch-Satterthwaite df
    df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    t_crit = float(stats.t.ppf(0.975, df))
    ci_low = (m1 - m2) - t_crit * se
    ci_high = (m1 - m2) + t_crit * se
    pooled_sd = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    cohen_d = (m1 - m2) / pooled_sd if pooled_sd > 0 else 0.0
    rel_lift = (m1 - m2) / m2 * 100.0 if m2 != 0 else float("nan")
    return {
        "free_delivery": m1,
        "control": m2,
        "abs_diff": m1 - m2,
        "rel_lift_pct": float(rel_lift),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "stat": float(t_stat),
        "test": "welch_t_test",
        "p_value": float(pval),
        "effect_size": float(cohen_d),
        "effect_metric": "cohens_d",
    }


def run_experiment_analysis() -> dict:
    print("[Phase 6] Running A/B experiment analysis (all 42,000 assigned users) ...")
    tables = load_clean_tables()
    cost_sheet = load_cost_sheet()
    margin = float(cost_sheet["gross_margin_on_goods"])

    orders = tables["orders_delivered"].copy()
    orders["net_revenue"] = margin * (orders["gmv"] - orders["discount"]) + orders["delivery_fee"]
    orders["cm_before_store"] = orders["net_revenue"] - orders["rider_cost_per_order"] - orders["packaging_cost"]
    orders["cm_after_alloc"] = orders["cm_before_store"] - orders["night_store_cost_allocated"]

    customers = tables["customers"].copy()
    exp = tables["experiment"].copy()
    users = exp.merge(customers, on="customer_id", how="left")
    users["signup_tenure_days"] = (pd.Timestamp("2026-09-28") - users["signup_date"]).dt.days

    # Pre-launch behavior (Weeks 1-8, before 2026-09-28)
    pre = orders.loc[orders["is_since_launch"] == 0]
    pre_agg = pre.groupby("customer_id", as_index=False).agg(
        pre_orders=("order_id", "count"),
        pre_gmv=("gmv", "sum"),
    )

    # Post-launch night behavior (Weeks 9-16)
    night = orders.loc[(orders["is_since_launch"] == 1) & (orders["is_night"] == 1)]
    night_agg = night.groupby("customer_id", as_index=False).agg(
        night_orders=("order_id", "count"),
        night_gmv=("gmv", "sum"),
        night_refunds=("refund_amount", "sum"),
        night_net_revenue=("net_revenue", "sum"),
        night_cm_before_store=("cm_before_store", "sum"),
        night_cm_after_alloc=("cm_after_alloc", "sum"),
        night_delivery_fee=("delivery_fee", "sum"),
    )

    # Post-launch ALL (night + day) behavior
    post_all = orders.loc[orders["is_since_launch"] == 1]
    post_all_agg = post_all.groupby("customer_id", as_index=False).agg(
        total_post_orders=("order_id", "count"),
        total_post_gmv=("gmv", "sum"),
        total_post_cm_after_alloc=("cm_after_alloc", "sum"),
    )

    # Merge onto ALL 42,000 assigned users (zero-order users filled with 0!)
    u = (
        users.merge(pre_agg, on="customer_id", how="left")
        .merge(night_agg, on="customer_id", how="left")
        .merge(post_all_agg, on="customer_id", how="left")
    )
    fill_cols = [
        "pre_orders", "pre_gmv", "night_orders", "night_gmv", "night_refunds",
        "night_net_revenue", "night_cm_before_store", "night_cm_after_alloc",
        "night_delivery_fee", "total_post_orders", "total_post_gmv", "total_post_cm_after_alloc",
    ]
    u[fill_cols] = u[fill_cols].fillna(0.0)
    u["converted_night"] = (u["night_orders"] >= 1).astype(int)
    u["repeat_night"] = (u["night_orders"] >= 2).astype(int)

    fd = u.loc[u["experiment_group"] == "free_delivery"]
    ct = u.loc[u["experiment_group"] == "control"]

    # --- 1. Randomization & balance checks ---
    n_fd, n_ct = len(fd), len(ct)
    srm_chi2, srm_p = stats.chisquare([n_fd, n_ct], f_exp=[len(u) / 2, len(u) / 2])
    city_ct = pd.crosstab(u["city"], u["experiment_group"])
    city_chi2, city_p, _, _ = stats.chi2_contingency(city_ct)

    balance = {
        "n_free_delivery": int(n_fd),
        "n_control": int(n_ct),
        "share_free_delivery_pct": round(100.0 * n_fd / len(u), 2),
        "srm_chi2": float(srm_chi2),
        "srm_p_value": float(srm_p),
        "city_chi2": float(city_chi2),
        "city_p_value": float(city_p),
        "city_distribution": city_ct.to_dict(),
        "pre_orders_test": welch_ttest_summary(fd["pre_orders"].values, ct["pre_orders"].values),
        "pre_gmv_test": welch_ttest_summary(fd["pre_gmv"].values, ct["pre_gmv"].values),
        "signup_tenure_test": welch_ttest_summary(fd["signup_tenure_days"].values, ct["signup_tenure_days"].values),
    }

    # --- 2. Primary & Secondary KPI tests (denominator = ALL assigned users!) ---
    metrics = {
        "night_conversion_rate": two_prop_ztest(int(fd["converted_night"].sum()), n_fd, int(ct["converted_night"].sum()), n_ct),
        "night_orders_per_assigned_user": welch_ttest_summary(fd["night_orders"].values, ct["night_orders"].values),
        "night_repeat_rate_all_assigned": two_prop_ztest(int(fd["repeat_night"].sum()), n_fd, int(ct["repeat_night"].sum()), n_ct),
        "night_net_revenue_per_user": welch_ttest_summary(fd["night_net_revenue"].values, ct["night_net_revenue"].values),
        "night_gmv_per_user": welch_ttest_summary(fd["night_gmv"].values, ct["night_gmv"].values),
        "night_cm_before_store_per_user": welch_ttest_summary(fd["night_cm_before_store"].values, ct["night_cm_before_store"].values),
        "night_cm_after_alloc_per_user": welch_ttest_summary(fd["night_cm_after_alloc"].values, ct["night_cm_after_alloc"].values),
        "total_post_orders_per_user": welch_ttest_summary(fd["total_post_orders"].values, ct["total_post_orders"].values),
        "total_post_cm_per_user": welch_ttest_summary(fd["total_post_cm_after_alloc"].values, ct["total_post_cm_after_alloc"].values),
    }

    # Order-level / conditional buyer metrics (explicitly labeled as conditional!)
    n_fd_ord = night.loc[night["experiment_group"] == "free_delivery"]
    n_ct_ord = night.loc[night["experiment_group"] == "control"]
    conditional_metrics = {
        "night_aov_order_level": welch_ttest_summary(n_fd_ord["gmv"].values, n_ct_ord["gmv"].values),
        "night_avg_delivery_fee": welch_ttest_summary(n_fd_ord["delivery_fee"].values, n_ct_ord["delivery_fee"].values),
        "night_refund_rate_pct_free_delivery": round(100.0 * n_fd_ord["refund_amount"].sum() / n_fd_ord["gmv"].sum(), 2),
        "night_refund_rate_pct_control": round(100.0 * n_ct_ord["refund_amount"].sum() / n_ct_ord["gmv"].sum(), 2),
        "night_repeat_rate_among_buyers_fd": round(100.0 * fd["repeat_night"].sum() / fd["converted_night"].sum(), 2),
        "night_repeat_rate_among_buyers_ct": round(100.0 * ct["repeat_night"].sum() / ct["converted_night"].sum(), 2),
        "night_repeat_test_among_buyers": two_prop_ztest(
            int(fd["repeat_night"].sum()), int(fd["converted_night"].sum()),
            int(ct["repeat_night"].sum()), int(ct["converted_night"].sum()),
        ),
        "orders_per_buyer_fd": round(float(n_fd_ord.shape[0] / fd["converted_night"].sum()), 4),
        "orders_per_buyer_ct": round(float(n_ct_ord.shape[0] / ct["converted_night"].sum()), 4),
    }

    # --- 3. Weekly novelty-effect analysis (Weeks 9 to 16) ---
    weekly_rows = []
    for wk in sorted(night["week_number"].unique()):
        w_df = night.loc[night["week_number"] == wk]
        wk_start = w_df["week_start_date"].iloc[0]
        fd_w_orders = int((w_df["experiment_group"] == "free_delivery").sum())
        ct_w_orders = int((w_df["experiment_group"] == "control").sum())
        fd_rate = fd_w_orders / n_fd
        ct_rate = ct_w_orders / n_ct
        lift = 100.0 * (fd_rate - ct_rate) / ct_rate if ct_rate > 0 else 0.0
        # User-level counts for this week
        fd_vec = np.zeros(n_fd)
        ct_vec = np.zeros(n_ct)
        fd_vc = w_df.loc[w_df["experiment_group"] == "free_delivery"].groupby("customer_id").size().values
        ct_vc = w_df.loc[w_df["experiment_group"] == "control"].groupby("customer_id").size().values
        fd_vec[:len(fd_vc)] = fd_vc
        ct_vec[:len(ct_vc)] = ct_vc
        wt = welch_ttest_summary(fd_vec, ct_vec)
        weekly_rows.append({
            "week_number": int(wk),
            "week_start_date": wk_start,
            "fd_orders": fd_w_orders,
            "ct_orders": ct_w_orders,
            "fd_orders_per_user": round(fd_rate, 4),
            "ct_orders_per_user": round(ct_rate, 4),
            "abs_lift": round(fd_rate - ct_rate, 4),
            "rel_lift_pct": round(lift, 2),
            "ci95_low": round(wt["ci95_low"], 4),
            "ci95_high": round(wt["ci95_high"], 4),
            "p_value": wt["p_value"],
        })

    # --- 4. City-wise experiment lift ---
    city_exp_rows = []
    for city in sorted(u["city"].unique()):
        uc = u.loc[u["city"] == city]
        fdc = uc.loc[uc["experiment_group"] == "free_delivery"]
        ctc = uc.loc[uc["experiment_group"] == "control"]
        wt = welch_ttest_summary(fdc["night_orders"].values, ctc["night_orders"].values)
        city_exp_rows.append({
            "city": city,
            "n_fd": int(len(fdc)),
            "n_ct": int(len(ctc)),
            "fd_orders_per_user": round(wt["free_delivery"], 4),
            "ct_orders_per_user": round(wt["control"], 4),
            "rel_lift_pct": round(wt["rel_lift_pct"], 2),
            "p_value": wt["p_value"],
        })

    results = {
        "balance": balance,
        "metrics_all_assigned": metrics,
        "conditional_metrics": conditional_metrics,
        "weekly_novelty": weekly_rows,
        "city_lift": city_exp_rows,
    }

    (PROCESSED_DIR / "experiment_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(weekly_rows).to_csv(PROCESSED_DIR / "experiment_weekly.csv", index=False)
    pd.DataFrame(city_exp_rows).to_csv(PROCESSED_DIR / "experiment_by_city.csv", index=False)
    print("[Phase 6] Experiment analysis complete!")
    return results


if __name__ == "__main__":
    run_experiment_analysis()
