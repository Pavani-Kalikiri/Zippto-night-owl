"""
Reusable styling, KPI cards, and chart builders for the Zippto Night Owl Streamlit dashboard.
Uses a clean white executive theme with modern typography and accessible colors.
"""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Executive palette (clean white background)
NAVY = "#0F172A"
SLATE = "#475569"
BORDER = "#E2E8F0"
NIGHT_COLOR = "#1E3A8A"   # Deep indigo-blue
DAY_COLOR = "#0EA5E9"     # Bright sky blue
PROFIT_COLOR = "#059669"  # Emerald green
LOSS_COLOR = "#DC2626"    # Crimson red
AMBER = "#D97706"
CITY_COLORS = {
    "Bengaluru": "#1E3A8A",
    "Mumbai": "#0EA5E9",
    "Gurugram": "#D97706",
    "Hyderabad": "#059669",
}


def inject_clean_css() -> None:
    """Apply clean white background, card borders, and crisp typography."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #FFFFFF;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #F8FAFC;
            border-right: 1px solid #E2E8F0;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            margin-bottom: 10px;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.75rem;
            color: #64748B;
            margin-top: 3px;
        }
        .kpi-neg {
            color: #DC2626 !important;
        }
        .kpi-pos {
            color: #059669 !important;
        }
        .hero-bar {
            background: linear-gradient(90deg, #0F172A 0%, #1E3A8A 100%);
            color: #FFFFFF;
            padding: 20px 24px;
            border-radius: 14px;
            margin-bottom: 18px;
        }
        .hero-bar h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .hero-bar p {
            margin: 6px 0 0 0;
            font-size: 0.92rem;
            color: #CBD5E1;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "", tone: str = "neutral") -> None:
    """Render a crisp KPI card HTML snippet."""
    tone_cls = "kpi-neg" if tone == "neg" else "kpi-pos" if tone == "pos" else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value {tone_cls}">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_inr_compact(val: float) -> str:
    """Format INR values cleanly in Crore/Lakh or exact rupees."""
    sign = "-" if val < 0 else ""
    av = abs(val)
    if av >= 1e7:
        return f"{sign}₹{av / 1e7:.2f} Cr"
    if av >= 1e5:
        return f"{sign}₹{av / 1e5:.2f} L"
    return f"{sign}₹{av:,.0f}"


def style_plotly(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    """Apply consistent clean white styling to every Plotly chart."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=NAVY, family="sans-serif")),
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=20, r=20, t=46, b=36),
        font=dict(color=SLATE, size=11),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER)
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor=BORDER)
    return fig
