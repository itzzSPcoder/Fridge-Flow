# FRIDGEFLOW — Food Inventory Management System 🍽️

FRIDGEFLOW is a Streamlit-based, lightweight Food Inventory Management System designed for universities, catering operations, and institutions that need to manage inventory across multiple outlets. It offers dashboards, demand forecasting, EOQ calculations, expiry/waste management, and analytics to help reduce waste and optimize procurement.

---

## 🚀 Highlights

- Clean, mobile-friendly Streamlit UI with multiple pages (Dashboard, Analytics, Forecasting, Expiry Management, EOQ Calculator, Waste Analysis).
- Built-in forecasting modules and model storage (see `pages/3_🔮_Forecasting.py` and `database.py` → `ForecastModel`).
- Database-backed (SQLite fallback for local dev; supports PostgreSQL via `DATABASE_URL`).
- Focus on reducing food waste and improving procurement decisions with EOQ and forecasting.

---

## 🔧 Key Features

- Real-time inventory dashboard and filters
- Demand forecasting and trend analysis
- Expiry & waste tracking and alerts
- Economic Order Quantity (EOQ) calculations
- Interactive visualizations using Plotly
- Database persistence and data migration utilities

---

## 🧰 Tech Stack

- Python >= 3.11
- Streamlit for UI
- Pandas, NumPy for data handling
- Plotly for interactive charts
- SQLAlchemy (ORM) and SQLite/Postgres for storage
- Forecasting libs: pmdarima, statsmodels, scikit-learn

Dependencies are listed in `pyproject.toml`.

---

## Getting started (Windows - cmd.exe)

1. Clone the repo and open a terminal:

```cmd
cd /d d:\Coding\Projects\FridgeFlow
```

2. (Optional) Create and activate a virtual environment:

```cmd
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:

```cmd
pip install --upgrade pip
pip install -r requirements.txt  :: OR install from `pyproject.toml` per your workflow
```

4. Run the app:

```cmd
streamlit run app.py
```

Open your browser at: http://localhost:8501

> Tip: Use the **Load Sample Data** button on the sidebar to populate demo items quickly.

---

## Project Layout (important files)

- `app.py` — Streamlit app entry point and UI layout
- `database.py` — SQLAlchemy models, initialization, and seed/migration helpers
- `pages/` — Streamlit multi-page scripts (Dashboard, Analytics, Forecasting, etc.)
- `utils/` — helper modules: data processing, forecasting, EOQ calculation, waste analysis
- `food_inventory.db` — local SQLite DB (auto-created; should be ignored in git)
- `pyproject.toml`, `uv.lock` — project metadata and dependency lock

---

## Database

- Defaults to local SQLite (`food_inventory.db`). To use Postgres, set `DATABASE_URL` environment variable before starting the app:

```cmd
set DATABASE_URL=postgresql://user:pass@host:5432/dbname
```

- Use `Load Sample Data` or `database.seed_initial_data()` to populate the database for demo/testing.

---

## Development & Contributions

- Please open issues for bugs and feature requests. For code contributions:
  1. Fork the repository
  2. Create a feature branch (`git checkout -b feat/my-feature`)
  3. Add tests and documentation
  4. Open a PR describing your changes

- Code style: follow standard Python formatting (Black / isort optional)

---

## Recommended .gitignore (I can add this for you)

```
# Virtual environment
foodinv/
.venv/

# Database and caches
food_inventory.db
__pycache__/
*.pyc

# IDEs
.vscode/
.idea/

# System
.DS_Store

```

---

## Tests

There are no automated tests included yet — contributions adding unit/integration tests are welcomed.

---

## License

Add a `LICENSE` file to this repository and include the license name here.

---

## Need more?

I can also:
- Add a `.gitignore` with the recommended entries above
- Generate a `requirements.txt` from the `pyproject.toml`
- Commit and push these changes to your remote repository (provide remote URL or give permission to add `origin`)
- Add a short `CONTRIBUTING.md` and a MIT/BSD/Apache `LICENSE` template

Tell me which you'd like me to do next and I’ll proceed.