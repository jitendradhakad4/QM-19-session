# E-Commerce Profitability Decision-Support App

An interactive Streamlit web application for diagnosing e-commerce profitability drivers, reconciling sales/returns/costs into contribution profit, and evaluating counterfactual What-If and Goal-Seeking scenarios.

## Features

- **In-Memory CSV Upload & Validation:** Upload any compatible e-commerce orders CSV (regardless of filename). Uploaded data is processed strictly in server memory for your active browser session—never written to disk, logged, transmitted externally, or shared across sessions.
- **Automated Data Cleaning & Reconciliation:** Standardizes known city synonyms (e.g., `Bangalore` -> `Bengaluru`), normalizes return flags, preserves missing customer ratings without fabrication, and verifies exact financial reconciliation.
- **Executive Overview & Financial Waterfall:** Reconciles Gross Sales, Discounts, Net Sales (Pre-Return), Refunded Sales, Realized Net Revenue, COGS, Delivery Cost, Return Handling Cost, and Contribution Profit.
- **Profitability Diagnostics:** Segment breakdowns across Category, Product, Campaign, Sales Channel, City, Discount Bands, Return Reasons, and Delivery SLA performance.
- **Dynamic Management Insights & Priorities:** Automatically summarizes key findings and ranks intervention priorities from the uploaded dataset.
- **What-If, Sensitivity & Goal Seeking:** Order-level counterfactual simulator without double-counting, one-at-a-time sensitivity analysis, and a Goal-Seeking planner that distinguishes feasible plans from proven unattainable targets (and unfound search targets under non-linear elasticity).

## Local Setup & Execution

Tested with **Python 3.13** (`3.13.17`).

### 1. Create and verify a virtual environment

On macOS/Linux:
```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On Windows:
```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run the application locally

On macOS/Linux:
```bash
.venv/bin/python -m streamlit run app.py
```

On Windows:
```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`) and upload a compatible CSV dataset in the sidebar.

## Cloud Deployment (Streamlit Community Cloud)

1. Push the repository (`app.py`, `analytics.py`, `requirements.txt`, `.python-version`, `.gitignore`, `README.md`) to GitHub—ensuring no CSV datasets, `.venv/`, or secrets are included.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create a new app pointing to your GitHub repository, branch `main`, and main file `app.py`.
3. Under **Advanced settings**, ensure Python version **3.13** is selected (also recorded in `.python-version`).
4. Deploy and upload your CSV directly through the application sidebar.

> **Classroom Privacy Note:** Do not upload confidential, proprietary, or personally identifiable customer data to public deployments.
