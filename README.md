# 🦉 Zippto Night Owl — Are Late-Night Orders Making or Losing Money?

End-to-end **Data Analyst (Gen AI)** portfolio project analyzing 16 weeks (**340,249 raw rows → 316,981 cleaned delivered orders**) of a 10-minute grocery delivery app across 4 Indian cities (`Bengaluru`, `Mumbai`, `Gurugram`, `Hyderabad`).

## 📌 Business Problem
Zippto launched midnight–04:00 IST delivery eight weeks ago (`2026-09-28`) and randomly waived delivery fees for half of its **42,000** users.
- **CFO hypothesis:** Late-night operations lose money.
- **Growth hypothesis:** Night delivery builds customer loyalty and repeat orders.
- **Goal:** Deliver a data-backed, SQL + Python verified recommendation for the executive team.

## 🔑 Key Verified Findings

| Metric | Actual Result |
| :--- | :--- |
| Cleaned delivered orders (16 weeks) | **316,981** |
| Duplicate rows removed / UTC rows standardized | **3,702** / **102,224** |
| Night share since launch (00:00–04:00 IST) | **16.89%** (29,343 orders) |
| Night vs. Day AOV (GMV) | **₹475.08** vs. **₹575.30** |
| Night vs. Day On-Time % | **80.31%** vs. **66.58%** |
| Night vs. Day CM / Order *(incl. 0-order store-nights)* | **₹-21.52** vs. **₹97.17** |
| Most negative night CM city | **Hyderabad** (₹-52.14/order) |
| Night repeat rate (≥2 night orders) | **85.72%** |
| Free-delivery A/B lift (night orders / assigned user) | **+14.85%** (N=42,000 ITT) |
| 28-day night demand forecast (Ridge Regression) | **13,434** orders |

## 🗂️ Repository Structure

```text
zippto-night-owl/
├── data/                # Raw (gitignored) & processed analytical outputs + cleaning audit
├── notebooks/           # 5 reproducible Jupyter notebooks (01–05)
├── sql/                 # schema.sql, data_quality.sql, business_questions.sql, unit_economics.sql
├── src/                 # Modular Python pipeline (loader, cleaning, DB, analysis, A/B, forecast, AI)
├── dashboard/           # Interactive Streamlit dashboard (clean white executive theme)
├── tests/               # Automated pytest suite (SQL vs Python parity + AI SQL guardrails)
├── requirements.txt
├── LICENSE
└── README.md
```

## 🛠️ Tech Stack
`Python 3.11` · `Pandas` · `NumPy` · `SQLite / SQL` · `SciPy` · `Statsmodels` · `Scikit-learn` · `Matplotlib` · `Seaborn` · `Plotly` · `Streamlit` · `Pytest` · `Gen AI (Validated Read-Only SQL)`

## ▶️ Quick Start

```bash
# 1. Create & activate virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the complete end-to-end pipeline (after placing raw files in data/raw/)
python src/data_cleaning.py
python src/build_database.py
python src/analysis.py
python src/experiment_analysis.py
python src/forecasting.py

# 4. Run automated verification tests
pytest -v

# 5. Launch the interactive dashboard
streamlit run dashboard/app.py
```

## 🧪 Example SQL (Q12: Free-Delivery Experiment, Full ITT Denominator)

```sql
WITH group_users AS (
    SELECT experiment_group, COUNT(*) AS assigned_users
    FROM experiment_assignments GROUP BY experiment_group
),
group_orders AS (
    SELECT ea.experiment_group, COUNT(o.order_id) AS night_orders
    FROM experiment_assignments ea
    LEFT JOIN orders o
      ON ea.customer_id = o.customer_id
     AND o.is_since_launch = 1 AND o.is_night = 1
    GROUP BY ea.experiment_group
)
SELECT gu.experiment_group, gu.assigned_users, go.night_orders,
       ROUND(1.0 * go.night_orders / gu.assigned_users, 4) AS night_orders_per_user
FROM group_users gu
JOIN group_orders go ON gu.experiment_group = go.experiment_group;
```

