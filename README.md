# Neoverse Fintech — Exploratory Data Analysis

A complete, reproducible EDA of a synthetic digital-wallet & lending customer portfolio (5,000 customers × 25 features). Built to demonstrate how data scientists explore data, extract patterns, and turn them into business recommendations before modeling.

## 📁 What's inside

| File / Folder | Purpose |
|---------------|---------|
| `src/eda_pipeline.py` | Full EDA pipeline: generates the dataset, runs descriptive + inferential statistics, renders 8 static charts, drafts insights, and assembles the HTML report |
| `streamlit_app.py` | Interactive Streamlit dashboard with live filters, KPI cards, Plotly charts, and CSV download |
| `report.html` | Self-contained HTML report — executive snapshot, data overview, distributions, correlation matrix, churn & lending deep-dives, time trends, interactive Plotly panels, and 8 actionable insights |
| `data/neoverse_customers.csv` | The analyzed dataset (reproducible, seed 42) |
| `assets/` | 8 publication-quality static charts (PNG) |

## 🚀 Quick start

### Option 1 — Interactive dashboard (recommended)
```bash
# 1. Clone
git clone https://github.com/sanju-zxt/neoverse-fintech-eda.git
cd neoverse-fintech-eda

# 2. Install deps
pip install -r requirements.txt  # or install manually below

# 3. Run
streamlit run streamlit_app.py
```
Then open http://localhost:8501 and use the sidebar filters.

### Option 2 — Regenerate everything from scratch
```bash
python src/eda_pipeline.py
```
This regenerates `data/neoverse_customers.csv`, all 8 charts in `assets/`, and `report.html`.

### Option 3 — Just view the report
Open `report.html` in any browser. No server needed.

### Dependencies
```bash
pip install pandas numpy matplotlib seaborn scipy plotly streamlit
```

## 🔍 What the data contains

**Customer demographics:** age, gender, city tier (1/2/3), occupation, education  
**Financials:** income, credit score, wallet balance, monthly spend  
**Transactions:** txn count (30d), avg txn value  
**Lending:** loan approved, loan amount, interest rate, EMI  
**Engagement:** app opens (30d), feature adoption score, support tickets (30d)  
**Products:** premium tier, investment amount, insurance holdings  
**Acquisition:** referral source, last login days ago  
**Outcome:** churned (target)

## 📊 Key findings

1. **Creditworthiness drives wallet volume** — credit score correlates with monthly spend; use it to segment marketing spend.
2. **Engagement is the strongest churn lever** — low app-open users churn far more than high-engagement users.
3. **Support tickets are a churn warning signal** — significant correlation between tickets and churn.
4. **The 650–700 "approval cliff"** — loan approval jumps sharply near the credit-score threshold; a credit-builder coaching track is a clear opportunity.
5. **High EMI burden (>40% of income) predicts borrower churn** — flag these accounts for restructuring/retention.
6. **Referral customers are the stickiest** — lowest churn channel; double down on referral incentives.
7. **City-tier income gap is wide** — Tier 3 earns meaningfully less than Tier 1 → tier-based pricing & vernacular onboarding.
8. **Premium conversion skews to top income quartile** — don't pitch premium uniformly.

## 🧮 Statistics performed

- Descriptive statistics (mean, std, quartiles, skewness, kurtosis, missingness)
- Pearson correlations (top 12 feature pairs)
- Two-sample t-test: monthly spend by churn status
- Chi-square test: loan approval vs education
- One-way ANOVA: credit score by city tier

## 📈 Charts

1. `01_distributions.png` — Histograms + KDE of core numeric features
2. `02_categorical_bars.png` — Customer breakdown by categorical features
3. `03_correlation_heatmap.png` — Feature correlation matrix (lower triangle)
4. `04_churn_analysis.png` — Churn by credit tier, app opens, support tickets, wallet balance
5. `05_loan_analysis.png` — Approval deciles, interest-rate curve, loan amount by occupation, EMI burden
6. `06_income_vs_spend.png` — Income vs Spend bubble plot (size = app opens, color = credit score)
7. `07_time_series.png` — Monthly signups, avg spend, churn rate over time
8. `08_missing_data.png` — Missing data share by column

## 🛠️ Reproducibility

- Synthetic dataset generated with `RANDOM_SEED = 42` — fully reproducible
- Causal relationships injected (credit → approval/spend, income → balance, engagement → churn, etc.)
- Small amount of missing data injected (~2% income, ~1.5% credit score) to test handling

## 📄 License

MIT. Copyright 2026 Sanju.

---

**Dashboard:** `streamlit run streamlit_app.py` → http://localhost:8501  
**Report:** open `report.html` in your browser
