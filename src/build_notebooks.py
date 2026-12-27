"""
Generates the 5 clean, reproducible Jupyter notebooks in `notebooks/`:
  - 01_data_exploration.ipynb
  - 02_data_cleaning.ipynb
  - 03_exploratory_analysis.ipynb
  - 04_experiment_analysis.ipynb
  - 05_forecasting.ipynb
"""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def make_nb(title: str, intro: str, cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(f"# {title}\n\n{intro}")]
    for ctype, content in cells:
        if ctype == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(content))
        else:
            nb.cells.append(nbf.v4.new_code_cell(content))
    return nb


def build_all_notebooks() -> None:
    specs = [
        (
            "01_data_exploration.ipynb",
            "01 — Data Exploration & Initial Profiling",
            "Explores all raw files in `data/raw/` without modifying them.",
            [
                ("code", "import json\nfrom pathlib import Path\nimport pandas as pd\n\nRAW = Path('../data/raw')\nprint('Files:', [p.name for p in sorted(RAW.iterdir())])\ncost_sheet = json.loads((RAW / 'cost_sheet.json').read_text())\nprint('Cost sheet:', cost_sheet)"),
                ("code", "orders_raw = pd.read_csv(RAW / 'orders.csv')\nprint('Shape:', orders_raw.shape)\ndisplay(orders_raw.head(5))\nprint('\\nMissing values:\\n', orders_raw.isna().sum())\nprint('\\nCity raw spellings:\\n', orders_raw['city'].value_counts())\nprint('\\nStatus:\\n', orders_raw['status'].value_counts())\nprint('\\nsource_system x UTC Z flag:')\nprint(pd.crosstab(orders_raw['source_system'], orders_raw['created_at'].str.endswith('Z')))"),
                ("code", "for name in ['customers.csv', 'stores.csv', 'riders.csv', 'experiment_assignment.csv', 'cost_rider_by_hour.csv']:\n    df = pd.read_csv(RAW / name)\n    print(f'=== {name} {df.shape} ===')\n    print('Missing:', df.isna().sum().to_dict(), '| Exact dupes:', df.duplicated().sum())"),
            ],
        ),
        (
            "02_data_cleaning.ipynb",
            "02 — Data Cleaning & Audit Trail (M1)",
            "Runs the reproducible cleaning pipeline (`src/data_cleaning.py`) and inspects the audit log.",
            [
                ("code", "import sys, json\nfrom pathlib import Path\nsys.path.insert(0, str(Path('..').resolve()))\nfrom src.data_cleaning import run_cleaning\n\naudit = run_cleaning()\nprint(json.dumps(audit, indent=2))"),
                ("code", "import pandas as pd\nclean = pd.read_csv('../data/processed/orders_delivered_clean.csv')\nprint('Clean delivered rows:', len(clean))\nprint('Canonical cities:', sorted(clean['city'].unique()))\nprint('IST range:', clean['created_at_ist'].min(), 'to', clean['created_at_ist'].max())\nprint('Night orders pre-launch:', ((clean['is_night']==1) & (clean['is_since_launch']==0)).sum())"),
            ],
        ),
        (
            "03_exploratory_analysis.ipynb",
            "03 — Exploratory Analysis, 12 Questions & Unit Economics (M2 & M3)",
            "Validates Python/Pandas answers against SQLite SQL and explores contribution margins by city, hour, and week.",
            [
                ("code", "import sys\nfrom pathlib import Path\nimport pandas as pd\nsys.path.insert(0, str(Path('..').resolve()))\nfrom src.analysis import run_analysis\n\nans = run_analysis()\nprint('Q1 Delivered orders (16w):', ans['q1_delivered_orders_16w'])\nprint('Q3 Night share %:', ans['q3_night_share_pct'])\nprint('Q6 Night CM/order:', ans['q6_cm_night_per_order'], '| Day CM/order:', ans['q6_cm_day_per_order'])\nprint('Q7 Worst city:', ans['q7_worst_city'])\ndisplay(pd.DataFrame(ans['q7_city_night_ue']))"),
                ("code", "import matplotlib.pyplot as plt\nue_hr = pd.read_csv('../data/processed/ue_by_hour.csv')\ncolors = ['#DC2626' if v < 0 else '#059669' for v in ue_hr['cm_per_order']]\nplt.figure(figsize=(10, 4))\nplt.bar(ue_hr['order_hour_ist'], ue_hr['cm_per_order'], color=colors)\nplt.axhline(0, color='#334155', linestyle='--')\nplt.title('Contribution Margin per Order by IST Hour (Since Launch)')\nplt.xlabel('Hour (IST)'); plt.ylabel('CM / Order (INR)')\nplt.tight_layout(); plt.show()"),
            ],
        ),
        (
            "04_experiment_analysis.ipynb",
            "04 — Free-Delivery A/B Experiment Analysis (M4)",
            "Evaluates randomization balance, ITT lifts across all 42,000 assigned users, and weekly novelty effects.",
            [
                ("code", "import sys, pandas as pd\nfrom pathlib import Path\nsys.path.insert(0, str(Path('..').resolve()))\nfrom src.experiment_analysis import run_experiment_analysis\n\nres = run_experiment_analysis()\nprint('SRM p-value:', res['balance']['srm_p_value'])\nprint('City balance p-value:', res['balance']['city_p_value'])\ndisplay(pd.DataFrame(res['metrics_all_assigned']).T[['free_delivery','control','rel_lift_pct','p_value']])"),
                ("code", "wk = pd.read_csv('../data/processed/experiment_weekly.csv')\ndisplay(wk)\nimport matplotlib.pyplot as plt\nplt.figure(figsize=(9, 4))\nplt.plot(wk['week_number'], wk['fd_orders_per_user'], marker='o', label='Free Delivery')\nplt.plot(wk['week_number'], wk['ct_orders_per_user'], marker='o', label='Control')\nplt.title('Weekly Night Orders per Assigned User (Novelty Check)')\nplt.xlabel('Week Number'); plt.ylabel('Orders / Assigned User'); plt.legend(); plt.tight_layout(); plt.show()"),
            ],
        ),
        (
            "05_forecasting.ipynb",
            "05 — Four-Week Night Demand Forecasting (Bonus)",
            "Compares Seasonal Naive, Ridge Regression, and Holt-Winters with a strict time-based holdout split.",
            [
                ("code", "import sys, pandas as pd\nfrom pathlib import Path\nsys.path.insert(0, str(Path('..').resolve()))\nfrom src.forecasting import run_forecasting\n\nsum_fc = run_forecasting()\nprint('Best model:', sum_fc['best_model'])\ndisplay(pd.DataFrame(sum_fc['model_eval_city_day']).T)\ndisplay(pd.DataFrame(sum_fc['city_summary']))"),
            ],
        ),
    ]
    for fname, title, intro, cells in specs:
        nb = make_nb(title, intro, cells)
        nbf.write(nb, NB_DIR / fname)
        print(f"  - Wrote {NB_DIR / fname}")


if __name__ == "__main__":
    build_all_notebooks()
