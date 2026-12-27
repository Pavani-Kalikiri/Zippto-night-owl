"""
Phase 7: Interactive Streamlit Dashboard (Mandatory M5)
Title: ZIPTTO NIGHT OWL – BUSINESS PERFORMANCE ANALYTICS
Run: streamlit run dashboard/app.py
"""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components import (
    CITY_COLORS,
    DAY_COLOR,
    LOSS_COLOR,
    NIGHT_COLOR,
    PROFIT_COLOR,
    AMBER,
    format_inr_compact,
    inject_clean_css,
    render_kpi_card,
    style_plotly,
)
from src.data_loader import PROCESSED_DIR, load_cost_sheet
from src.ai_assistant import ask_the_data

st.set_page_config(
    page_title="ZIPTTO NIGHT OWL – Business Performance Analytics",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_clean_css()


# ---------------------------------------------------------------------------
# Cached Data Loaders (same cleaned dataset as SQL analysis!)
# ---------------------------------------------------------------------------
@st.cache_data
def load_dashboard_data():
    orders = pd.read_csv(
        PROCESSED_DIR / "orders_delivered_clean.csv",
        parse_dates=["created_at_ist"],
    )
    store_nights = pd.read_csv(
        PROCESSED_DIR / "store_nights.csv",
        parse_dates=["night_date"],
    )
    cost_sheet = load_cost_sheet()
    exp_res = json.loads((PROCESSED_DIR / "experiment_results.json").read_text(encoding="utf-8"))
    exp_weekly = pd.read_csv(PROCESSED_DIR / "experiment_weekly.csv")
    fc_hist = pd.read_csv(PROCESSED_DIR / "night_demand_history.csv", parse_dates=["date"])
    fc_pred = pd.read_csv(PROCESSED_DIR / "night_demand_forecast_28d.csv", parse_dates=["date"])
    fc_sum = json.loads((PROCESSED_DIR / "forecast_summary.json").read_text(encoding="utf-8"))
    ans = json.loads((PROCESSED_DIR / "business_answers.json").read_text(encoding="utf-8"))
    return orders, store_nights, cost_sheet, exp_res, exp_weekly, fc_hist, fc_pred, fc_sum, ans


orders, store_nights, cost_sheet, exp_res, exp_weekly, fc_hist, fc_pred, fc_sum, ans = load_dashboard_data()
MARGIN_RATE = float(cost_sheet["gross_margin_on_goods"])

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-bar">
        <h1>ZIPTTO NIGHT OWL – BUSINESS PERFORMANCE ANALYTICS</h1>
        <p>Late-Night Delivery (00:00–04:00 IST) Profitability, Unit Economics, A/B Experiment &amp; Demand Forecast · 4 Cities · 16 Weeks</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar Filters (all 7 requested filters!)
# ---------------------------------------------------------------------------
st.sidebar.header("Filters")

scope_mode = st.sidebar.radio(
    "Period Preset",
    ["Since Launch (W9–W16)", "All 16 Weeks (W1–W16)", "Custom Range"],
    index=0,
)

min_dt = orders["created_at_ist"].dt.date.min()
max_dt = orders["created_at_ist"].dt.date.max()
launch_dt = pd.Timestamp("2026-09-28").date()

if scope_mode == "Since Launch (W9–W16)":
    date_range = (launch_dt, max_dt)
elif scope_mode == "All 16 Weeks (W1–W16)":
    date_range = (min_dt, max_dt)
else:
    date_range = st.sidebar.date_input(
        "Date Range (IST)",
        value=(launch_dt, max_dt),
        min_value=min_dt,
        max_value=max_dt,
    )
    if len(date_range) != 2:
        date_range = (launch_dt, max_dt)

cities_all = sorted(orders["city"].unique().tolist())
sel_cities = st.sidebar.multiselect("City", cities_all, default=cities_all)

weeks_all = sorted(orders["week_number"].unique().tolist())
sel_weeks = st.sidebar.multiselect("Week Number", weeks_all, default=weeks_all)

hours_all = list(range(24))
sel_hours = st.sidebar.multiselect("Hour (IST)", hours_all, default=hours_all)

bands_all = sorted(orders["hour_band"].unique().tolist())
sel_bands = st.sidebar.multiselect("Hour Band", bands_all, default=bands_all)

sel_day_night = st.sidebar.multiselect("Night vs Day", ["Night", "Day"], default=["Night", "Day"])
sel_exp = st.sidebar.multiselect("Experiment Group", ["free_delivery", "control"], default=["free_delivery", "control"])

# Apply filters
f = orders.loc[
    (orders["created_at_ist"].dt.date >= date_range[0])
    & (orders["created_at_ist"].dt.date <= date_range[1])
    & (orders["city"].isin(sel_cities))
    & (orders["week_number"].isin(sel_weeks))
    & (orders["order_hour_ist"].isin(sel_hours))
    & (orders["hour_band"].isin(sel_bands))
    & (orders["day_night"].isin(sel_day_night))
    & (orders["experiment_group"].isin(sel_exp))
].copy()

if f.empty:
    st.warning("No delivered orders match the selected filters. Adjust filters in the sidebar.")
    st.stop()

# Filter store_nights to match date/city/week selection when Night is selected
sn_f = store_nights.copy()
sn_f["week_number"] = ((sn_f["night_date"] - pd.Timestamp("2026-08-03")).dt.days // 7 + 1).astype(int)
sn_f = sn_f.loc[
    (sn_f["night_date"].dt.date >= date_range[0])
    & (sn_f["night_date"].dt.date <= date_range[1])
    & (sn_f["city"].isin(sel_cities))
    & (sn_f["week_number"].isin(sel_weeks))
]

# Compute exact metrics respecting zero-order store-nights!
f["net_revenue"] = MARGIN_RATE * (f["gmv"] - f["discount"]) + f["delivery_fee"]
f["cm_before_store"] = f["net_revenue"] - f["rider_cost_per_order"] - f["packaging_cost"]

# When showing unfiltered full night slice, apply exact fixed store-night cost from store_nights
include_fixed_sc = (
    "Night" in sel_day_night
    and len(sel_exp) == 2
    and set(sel_hours).intersection({0, 1, 2, 3}) == {0, 1, 2, 3}
)
fixed_sc_total = float(sn_f["fixed_night_cost"].sum()) if include_fixed_sc else float(f["night_store_cost_allocated"].sum())

total_orders = len(f)
total_gmv = float(f["gmv"].sum())
net_gmv = float(f["net_gmv"].sum())
aov = total_gmv / total_orders
night_f = f.loc[f["is_night"] == 1]
night_share = 100.0 * len(night_f) / total_orders
on_time_pct = 100.0 * f["is_on_time"].mean()
total_cm = float(f["cm_before_store"].sum()) - fixed_sc_total
cm_per_order = total_cm / total_orders

if len(night_f) > 0:
    n_cust_cnt = night_f.groupby("customer_id")["order_id"].count()
    night_repeat_rate = 100.0 * (n_cust_cnt >= 2).mean()
else:
    night_repeat_rate = 0.0

# ---------------------------------------------------------------------------
# 9 KPI Cards (3x3 clean responsive grid)
# ---------------------------------------------------------------------------
r1 = st.columns(3)
with r1[0]:
    render_kpi_card("Total Delivered Orders", f"{total_orders:,}", f"{len(night_f):,} Night · {total_orders - len(night_f):,} Day")
with r1[1]:
    render_kpi_card("Total GMV", format_inr_compact(total_gmv), f"₹{total_gmv:,.0f}")
with r1[2]:
    render_kpi_card("Net GMV (GMV − Refunds)", format_inr_compact(net_gmv), f"Refund rate: {100.0 * f['refund_amount'].sum() / total_gmv:.2f}%")

r2 = st.columns(3)
with r2[0]:
    render_kpi_card("Average Order Value", f"₹{aov:,.2f}", f"Night AOV: ₹{night_f['gmv'].mean():,.2f}" if len(night_f) else "No night orders")
with r2[1]:
    render_kpi_card("Night Order Share", f"{night_share:.2f}%", "00:00–04:00 IST orders")
with r2[2]:
    render_kpi_card("On-Time Delivery %", f"{on_time_pct:.2f}%", "Delivered ≤ promised mins")

r3 = st.columns(3)
with r3[0]:
    render_kpi_card(
        "Contribution Margin (Total)",
        format_inr_compact(total_cm),
        f"Incl. ₹{fixed_sc_total/1e5:.2f} L night store cost",
        tone="pos" if total_cm >= 0 else "neg",
    )
with r3[1]:
    render_kpi_card(
        "Contribution Margin / Order",
        f"₹{cm_per_order:,.2f}",
        "After rider, packaging & store cost",
        tone="pos" if cm_per_order >= 0 else "neg",
    )
with r3[2]:
    render_kpi_card("Night Repeat Rate", f"{night_repeat_rate:.2f}%", "% of night buyers with ≥2 orders")

st.caption(
    f"Showing **{total_orders:,}** cleaned delivered orders · Date filter: `{date_range[0]}` to `{date_range[1]}` · "
    "Net revenue = `22% × (GMV − discount) + delivery_fee` (per `cost_sheet.json`)."
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_ue, tab_exp, tab_fc, tab_drill, tab_ai = st.tabs([
    "📊 Overview (12 Charts)",
    "💰 Unit Economics",
    "🧪 A/B Experiment",
    "📈 4-Week Forecast",
    "🔎 Store & Hour Drill-Down",
    "🤖 Ask the Data (AI)",
])

# ==================== TAB 1: OVERVIEW (All 12 Visualizations) ====================
with tab_overview:
    c1, c2 = st.columns(2)
    with c1:
        # 1. Night vs Day Orders
        dn_df = f.groupby("day_night", as_index=False).agg(orders=("order_id", "count"))
        fig1 = px.bar(
            dn_df, x="day_night", y="orders", color="day_night", text_auto=",",
            color_discrete_map={"Night": NIGHT_COLOR, "Day": DAY_COLOR},
        )
        fig1.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig1, "1. Night vs. Day Delivered Orders"), use_container_width=True)

    with c2:
        # 2. GMV by City
        cg_df = f.groupby("city", as_index=False).agg(gmv=("gmv", "sum"), net_gmv=("net_gmv", "sum")).sort_values("net_gmv", ascending=False)
        fig2 = px.bar(cg_df, x="city", y="net_gmv", color="city", text_auto=".3s", color_discrete_map=CITY_COLORS)
        fig2.update_layout(showlegend=False, yaxis_title="Net GMV (INR)")
        st.plotly_chart(style_plotly(fig2, "2. Net GMV by City"), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        # 3. Revenue by Hour
        hr_df = f.groupby(["order_hour_ist", "day_night"], as_index=False).agg(
            net_revenue=("net_revenue", "sum"),
            orders=("order_id", "count"),
            cm_before_store=("cm_before_store", "sum"),
            alloc_sc=("night_store_cost_allocated", "sum"),
        )
        fig3 = px.bar(
            hr_df, x="order_hour_ist", y="net_revenue", color="day_night",
            color_discrete_map={"Night": NIGHT_COLOR, "Day": DAY_COLOR},
        )
        st.plotly_chart(style_plotly(fig3, "3. Net Revenue by IST Hour"), use_container_width=True)

    with c4:
        # 4. Contribution Margin by City (exact store_nights cost for night!)
        cm_city = f.groupby("city", as_index=False).agg(cm_before_store=("cm_before_store", "sum"), alloc_sc=("night_store_cost_allocated", "sum"), orders=("order_id", "count"))
        if include_fixed_sc:
            sc_c = sn_f.groupby("city", as_index=False).agg(sc=("fixed_night_cost", "sum"))
            cm_city = cm_city.merge(sc_c, on="city", how="left").fillna({"sc": 0})
        else:
            cm_city["sc"] = cm_city["alloc_sc"]
        cm_city["total_cm"] = cm_city["cm_before_store"] - cm_city["sc"]
        cm_city["color"] = np.where(cm_city["total_cm"] >= 0, "Profit", "Loss")
        fig4 = px.bar(
            cm_city.sort_values("total_cm"), x="city", y="total_cm", color="color", text_auto=".3s",
            color_discrete_map={"Profit": PROFIT_COLOR, "Loss": LOSS_COLOR},
        )
        st.plotly_chart(style_plotly(fig4, "4. Total Contribution Margin by City (INR)"), use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        # 5. Contribution Margin per Order by Hour
        hr_df["cm_per_order"] = (hr_df["cm_before_store"] - hr_df["alloc_sc"]) / hr_df["orders"]
        hr_df["sign"] = np.where(hr_df["cm_per_order"] >= 0, "Profit", "Loss")
        fig5 = px.bar(
            hr_df, x="order_hour_ist", y="cm_per_order", color="sign",
            color_discrete_map={"Profit": PROFIT_COLOR, "Loss": LOSS_COLOR},
        )
        fig5.add_hline(y=0, line_dash="dash", line_color="#64748B")
        st.plotly_chart(style_plotly(fig5, "5. Contribution Margin per Order by IST Hour (INR)"), use_container_width=True)

    with c6:
        # 6. Night vs Day AOV
        aov_df = f.groupby(["city", "day_night"], as_index=False).agg(aov=("gmv", "mean"))
        fig6 = px.bar(
            aov_df, x="city", y="aov", color="day_night", barmode="group", text_auto=".0f",
            color_discrete_map={"Night": NIGHT_COLOR, "Day": DAY_COLOR},
        )
        st.plotly_chart(style_plotly(fig6, "6. Average Order Value (GMV): Night vs. Day by City"), use_container_width=True)

    c7, c8 = st.columns(2)
    with c7:
        # 7. On-Time Delivery Comparison
        ot_df = f.groupby(["city", "day_night"], as_index=False).agg(on_time_pct=("is_on_time", lambda s: 100.0 * s.mean()))
        fig7 = px.bar(
            ot_df, x="city", y="on_time_pct", color="day_night", barmode="group", text_auto=".1f",
            color_discrete_map={"Night": NIGHT_COLOR, "Day": DAY_COLOR},
        )
        fig7.update_yaxes(range=[0, 100], title="On-Time %")
        st.plotly_chart(style_plotly(fig7, "7. On-Time Delivery %: Night vs. Day"), use_container_width=True)

    with c8:
        # 8. Weekly Order Trends
        wk_df = f.groupby(["week_number", "day_night"], as_index=False).agg(orders=("order_id", "count"))
        fig8 = px.line(
            wk_df, x="week_number", y="orders", color="day_night", markers=True,
            color_discrete_map={"Night": NIGHT_COLOR, "Day": DAY_COLOR},
        )
        fig8.update_xaxes(dtick=1, title="Week Number")
        st.plotly_chart(style_plotly(fig8, "8. Weekly Order Trends"), use_container_width=True)

    c9, c10 = st.columns(2)
    with c9:
        # 9. Experiment Group Comparison (always full assigned denominator!)
        em = exp_res["metrics_all_assigned"]["night_orders_per_assigned_user"]
        exp_bar = pd.DataFrame({
            "Group": ["Free Delivery", "Control"],
            "Night Orders / Assigned User": [em["free_delivery"], em["control"]],
        })
        fig9 = px.bar(
            exp_bar, x="Group", y="Night Orders / Assigned User", color="Group", text_auto=".4f",
            color_discrete_map={"Free Delivery": PROFIT_COLOR, "Control": "#64748B"},
        )
        fig9.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig9, f"9. Experiment: Night Orders/User (+{em['rel_lift_pct']:.1f}% Lift)"), use_container_width=True)

    with c10:
        # 10. Night Repeat Customer Analysis
        if len(night_f) > 0:
            freq = night_f.groupby("customer_id")["order_id"].count()
            freq_bucket = freq.clip(upper=5).map({1: "1 order", 2: "2 orders", 3: "3 orders", 4: "4 orders", 5: "5+ orders"})
            fb_df = freq_bucket.value_counts().reindex(["1 order", "2 orders", "3 orders", "4 orders", "5+ orders"]).fillna(0).reset_index()
            fb_df.columns = ["Orders Bucket", "Customers"]
            fig10 = px.bar(fb_df, x="Orders Bucket", y="Customers", text_auto=",", color_discrete_sequence=[NIGHT_COLOR])
            st.plotly_chart(style_plotly(fig10, "10. Night Repeat Customer Frequency Distribution"), use_container_width=True)
        else:
            st.info("No night orders in current filter for repeat-customer chart.")

    c11, c12 = st.columns(2)
    with c11:
        # 11. Refund Analysis
        ref_df = f.groupby(["city", "day_night"], as_index=False).agg(gmv=("gmv", "sum"), refund=("refund_amount", "sum"))
        ref_df["refund_rate_pct"] = 100.0 * ref_df["refund"] / ref_df["gmv"]
        fig11 = px.bar(
            ref_df, x="city", y="refund_rate_pct", color="day_night", barmode="group", text_auto=".2f",
            color_discrete_map={"Night": NIGHT_COLOR, "Day": DAY_COLOR},
        )
        fig11.update_yaxes(title="Refund Rate (% of GMV)")
        st.plotly_chart(style_plotly(fig11, "11. Refund Rate (% of GMV): Night vs. Day"), use_container_width=True)

    with c12:
        # 12. Store Operating Cost Analysis (zero-order store-nights included!)
        sc_city = sn_f.groupby("city", as_index=False).agg(
            total_store_nights=("store_id", "count"),
            zero_order_nights=("has_zero_orders", "sum"),
            total_cost=("fixed_night_cost", "sum"),
            night_orders=("night_order_count", "sum"),
        )
        sc_city["zero_order_cost"] = sc_city["zero_order_nights"] * float(cost_sheet["night_store_cost_per_store_per_night_inr"])
        sc_city["active_cost"] = sc_city["total_cost"] - sc_city["zero_order_cost"]
        fig12 = go.Figure()
        fig12.add_bar(name="Active Store-Night Cost", x=sc_city["city"], y=sc_city["active_cost"], marker_color=NIGHT_COLOR)
        fig12.add_bar(name="Zero-Order Store-Night Cost", x=sc_city["city"], y=sc_city["zero_order_cost"], marker_color=LOSS_COLOR)
        fig12.update_layout(barmode="stack", yaxis_title="Fixed Cost (INR)")
        st.plotly_chart(style_plotly(fig12, "12. Night Store Operating Cost (Active vs. Zero-Order Nights)"), use_container_width=True)

# ==================== TAB 2: UNIT ECONOMICS ====================
with tab_ue:
    st.subheader("Night Delivery Unit Economics Waterfall & City Breakeven (Since Launch)")
    nb = ans["q6_night_breakdown"]
    wf = go.Figure(go.Waterfall(
        orientation="v",
        measure=["relative", "relative", "relative", "relative", "total"],
        x=["Net Revenue\n(22% margin + fee)", "Rider Cost\n(₹58/order)", "Packaging\n(₹7/order)", "Fixed Store Cost\n(incl. 0-order nights)", "Contribution Margin"],
        y=[
            nb["net_revenue"] / nb["orders"],
            -nb["rider_cost"] / nb["orders"],
            -nb["packaging_cost"] / nb["orders"],
            -nb["night_store_cost"] / nb["orders"],
            0,
        ],
        text=[
            f"₹{nb['net_revenue']/nb['orders']:.2f}",
            f"-₹{nb['rider_cost']/nb['orders']:.2f}",
            f"-₹{nb['packaging_cost']/nb['orders']:.2f}",
            f"-₹{nb['night_store_cost']/nb['orders']:.2f}",
            f"₹{ans['q6_cm_night_per_order']:.2f}",
        ],
        textposition="outside",
        increasing={"marker": {"color": PROFIT_COLOR}},
        decreasing={"marker": {"color": LOSS_COLOR}},
        totals={"marker": {"color": NAVY if ans["q6_cm_night_per_order"] >= 0 else LOSS_COLOR}},
    ))
    st.plotly_chart(style_plotly(wf, "Per-Order Night Contribution Margin Bridge (INR)", height=380), use_container_width=True)

    st.markdown("#### City-Wise Night Unit Economics (Exact `store_nights` Fixed Cost)")
    q7_df = pd.DataFrame(ans["q7_city_night_ue"])
    st.dataframe(
        q7_df[["city", "night_orders", "orders_per_store_night", "zero_order_store_nights", "net_revenue", "rider_cost", "packaging_cost", "fixed_store_cost", "total_cm", "cm_per_order"]],
        use_container_width=True,
    )
    be_df = pd.read_csv(PROCESSED_DIR / "city_breakeven_night.csv")
    fig_be = px.bar(
        be_df.melt(id_vars="city", value_vars=["orders_per_store_night_actual", "orders_per_store_night_breakeven"]),
        x="city", y="value", color="variable", barmode="group", text_auto=".1f",
        color_discrete_map={"orders_per_store_night_actual": NIGHT_COLOR, "orders_per_store_night_breakeven": AMBER},
    )
    st.plotly_chart(style_plotly(fig_be, "Actual vs. Breakeven Orders per Store-Night by City"), use_container_width=True)

# ==================== TAB 3: A/B EXPERIMENT ====================
with tab_exp:
    st.subheader("Free-Delivery Experiment (All 42,000 Assigned Users)")
    b = exp_res["balance"]
    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        render_kpi_card("Sample Ratio Mismatch (SRM)", f"p = {b['srm_p_value']:.4f}", f"FD: {b['n_free_delivery']:,} · Ctrl: {b['n_control']:,}", tone="pos" if b["srm_p_value"] >= 0.05 else "neg")
    with ec2:
        m_ord = exp_res["metrics_all_assigned"]["night_orders_per_assigned_user"]
        p_txt = "<0.0001" if m_ord["p_value"] < 0.0001 else f"{m_ord['p_value']:.4f}"
        render_kpi_card("Orders / User Lift", f"{m_ord['rel_lift_pct']:+.2f}%", f"p = {p_txt}", tone="pos" if m_ord["rel_lift_pct"] > 0 else "neg")
    with ec3:
        m_cm = exp_res["metrics_all_assigned"]["night_cm_after_alloc_per_user"]
        render_kpi_card("Night CM / User Impact", f"₹{m_cm['abs_diff']:+.2f}", f"FD ₹{m_cm['free_delivery']:.2f} vs Ctrl ₹{m_cm['control']:.2f}", tone="pos" if m_cm["abs_diff"] > 0 else "neg")

    fig_wk = go.Figure()
    fig_wk.add_scatter(x=exp_weekly["week_number"], y=exp_weekly["fd_orders_per_user"], mode="lines+markers", name="Free Delivery", line=dict(color=PROFIT_COLOR, width=2.5))
    fig_wk.add_scatter(x=exp_weekly["week_number"], y=exp_weekly["ct_orders_per_user"], mode="lines+markers", name="Control", line=dict(color="#64748B", width=2.5))
    fig_wk.update_xaxes(dtick=1, title="Week Number (Launch = Week 9)")
    fig_wk.update_yaxes(title="Night Orders / Assigned User")
    st.plotly_chart(style_plotly(fig_wk, "Novelty Check: Weekly Night Orders per Assigned User (W9–W16)", height=360), use_container_width=True)

    itt_rows = []
    for k, v in exp_res["metrics_all_assigned"].items():
        itt_rows.append({
            "Metric (ITT, N=42,000)": k,
            "Free Delivery": round(v["free_delivery"], 4),
            "Control": round(v["control"], 4),
            "Abs Diff": round(v["abs_diff"], 4),
            "Rel Lift %": round(v["rel_lift_pct"], 2),
            "95% CI": f"[{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}]",
            "p-value": "< 0.0001" if v["p_value"] < 0.0001 else f"{v['p_value']:.4f}",
        })
    st.dataframe(pd.DataFrame(itt_rows), use_container_width=True)

# ==================== TAB 4: 4-WEEK FORECAST ====================
with tab_fc:
    st.subheader(f"4-Week Night Demand Forecast · Selected Model: {fc_sum['best_model']}")
    fc_city_opt = st.selectbox("Select Scope", ["All Cities (Combined)"] + sorted(fc_pred["city"].unique().tolist()))
    if fc_city_opt == "All Cities (Combined)":
        h = fc_hist.groupby("date", as_index=False)["orders"].sum()
        p = fc_pred.groupby("date", as_index=False)[["forecast", "ci95_low", "ci95_high"]].sum()
    else:
        h = fc_hist.loc[fc_hist["city"] == fc_city_opt]
        p = fc_pred.loc[fc_pred["city"] == fc_city_opt]

    fig_fc = go.Figure()
    fig_fc.add_scatter(x=h["date"], y=h["orders"], mode="lines+markers", name="Historical Actuals", line=dict(color=NIGHT_COLOR, width=2))
    fig_fc.add_scatter(x=p["date"], y=p["forecast"], mode="lines+markers", name="28-Day Forecast", line=dict(color=PROFIT_COLOR, width=2.5, dash="dash"))
    fig_fc.add_scatter(x=p["date"], y=p["ci95_high"], mode="lines", line=dict(width=0), showlegend=False)
    fig_fc.add_scatter(x=p["date"], y=p["ci95_low"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(5,150,105,0.15)", name="95% Prediction Interval")
    st.plotly_chart(style_plotly(fig_fc, f"Night Orders Forecast (Next 28 Days) — {fc_city_opt}", height=390), use_container_width=True)

    st.markdown("#### Holdout Model Comparison & City 28-Day Summary")
    mc1, mc2 = st.columns(2)
    with mc1:
        st.dataframe(pd.DataFrame(fc_sum["model_eval_city_day"]).T.reset_index().rename(columns={"index": "Model (City-Day)"}), use_container_width=True)
    with mc2:
        st.dataframe(pd.DataFrame(fc_sum["city_summary"]), use_container_width=True)

# ==================== TAB 5: STORE & HOUR DRILL-DOWN ====================
with tab_drill:
    st.subheader("City, Store, Date & Hour Drill-Down")
    drill_level = st.radio("Group By", ["Store", "City & Hour", "Date"], horizontal=True)
    if drill_level == "Store":
        d_df = (
            f.groupby(["city", "store_id", "night_enabled"], as_index=False)
            .agg(
                orders=("order_id", "count"),
                night_orders=("is_night", "sum"),
                net_gmv=("net_gmv", "sum"),
                aov=("gmv", "mean"),
                on_time_pct=("is_on_time", lambda s: 100.0 * s.mean()),
                refund_rate_pct=("refund_amount", lambda s: 0.0),
                cm_before_store=("cm_before_store", "sum"),
                alloc_sc=("night_store_cost_allocated", "sum"),
            )
        )
        gmv_by_s = f.groupby("store_id")["gmv"].sum().to_dict()
        ref_by_s = f.groupby("store_id")["refund_amount"].sum().to_dict()
        d_df["refund_rate_pct"] = d_df["store_id"].map(lambda s: 100.0 * ref_by_s[s] / gmv_by_s[s])
        d_df["cm_after_alloc"] = d_df["cm_before_store"] - d_df["alloc_sc"]
        d_df = d_df.sort_values("cm_after_alloc")
    elif drill_level == "City & Hour":
        d_df = (
            f.groupby(["city", "order_hour_ist", "day_night"], as_index=False)
            .agg(
                orders=("order_id", "count"),
                aov=("gmv", "mean"),
                on_time_pct=("is_on_time", lambda s: 100.0 * s.mean()),
                cm_per_order=("cm_before_store", "mean"),
                alloc_sc_avg=("night_store_cost_allocated", "mean"),
            )
        )
        d_df["cm_after_alloc_per_order"] = d_df["cm_per_order"] - d_df["alloc_sc_avg"]
    else:
        d_df = (
            f.groupby(["order_date_ist", "day_night"], as_index=False)
            .agg(
                orders=("order_id", "count"),
                net_gmv=("net_gmv", "sum"),
                on_time_pct=("is_on_time", lambda s: 100.0 * s.mean()),
                cm_before_store=("cm_before_store", "sum"),
            )
        )
    st.dataframe(d_df.round(2), use_container_width=True, height=440)

# ==================== TAB 6: AI ASK THE DATA ====================
with tab_ai:
    st.subheader("Ask the Data (Read-Only Validated SQL)")
    st.caption(
        "Every answer is executed directly against `data/processed/zippto_night_owl.db` in SQLite read-only mode (`mode=ro`). "
        "DDL/DML statements (`DROP`, `DELETE`, `UPDATE`, `INSERT`, etc.) are strictly blocked."
    )
    presets = [
        "Which city loses the most money at night?",
        "What is the most profitable hour?",
        "Does free delivery increase repeat orders?",
        "What is the average night order value?",
        "Which city has the highest night demand?",
        "Are night customers also ordering during daytime?",
        "What is the refund rate for night vs day orders?",
        "Which city has the most zero-order store nights?",
    ]
    picked = st.selectbox("Pick an example question:", ["-- Type my own --"] + presets)
    user_q = st.text_input("Your question:", value="" if picked == "-- Type my own --" else picked)
    if st.button("Run Read-Only Query", type="primary") and user_q.strip():
        res = ask_the_data(user_q)
        st.caption(f"Engine: **{res['source']}** · Guardrail status: **{'VALID READ-ONLY' if res['valid'] else 'BLOCKED'}**")
        st.markdown(f"**{res['explanation']}**")
        st.code(res["sql"], language="sql")
        if res["valid"]:
            st.dataframe(res["df"], use_container_width=True)
        else:
            st.error(res["error"])
