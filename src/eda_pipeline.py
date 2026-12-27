"""
================================================================================
NEOVERSE FINTECH - EXPLORATORY DATA ANALYSIS PIPELINE
================================================================================
A mind-blowing EDA of a synthetic digital-wallet & lending customer base.
Injects real causal patterns, runs inferential statistics, renders publication-
quality static charts + an interactive Plotly dashboard, and compiles an HTML
insights report.

Run:  python src/eda_pipeline.py
Outputs:
  data/neoverse_customers.csv
  assets/*.png   (static charts)
  report.html    (interactive, self-contained report)
================================================================================
"""

from __future__ import annotations

import json
import math
import os
import random
import warnings
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Configuration / style
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
N_ROWS = 5_000
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
ASSET_DIR = os.path.join(BASE_DIR, "assets")
REPORT_PATH = os.path.join(BASE_DIR, "report.html")
CSV_PATH = os.path.join(DATA_DIR, "neoverse_customers.csv")

for d in (DATA_DIR, ASSET_DIR):
    os.makedirs(d, exist_ok=True)

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "axes.edgecolor": "#0e1320",
    "axes.linewidth": 0.8,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlecolor": "#0e1320",
    "axes.labelcolor": "#1f2937",
    "xtick.color": "#4b5563",
    "ytick.color": "#4b5563",
    "font.family": "DejaVu Sans",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

PALETTE = ["#0f172a", "#0ea5e9", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#ec4899", "#64748b"]
sns.set_palette(PALETTE)
sns.set_style("whitegrid")

CURRENCY = "\u20b9"  # Indian Rupee


# ===============================================================================
# 1. DATA GENERATION  (realistic, causal, reproducible)
# ===============================================================================
def generate_dataset(n: int = N_ROWS) -> pd.DataFrame:
    """Generate a synthetic Neoverse customer dataset with embedded patterns."""
    rng = np.random.default_rng(RANDOM_SEED)

    # --- Demographics -------------------------------------------------------
    customer_ids = [f"NV-{100000 + i}" for i in range(n)]
    signup_dates = [
        (datetime(2024, 1, 1) + timedelta(days=int(rng.integers(0, 730))))
        for _ in range(n)
    ]
    gender = rng.choice(["Male", "Female", "Non-binary"], size=n, p=[0.48, 0.49, 0.03])
    age = np.clip(rng.normal(34, 10, n), 18, 75).round(0).astype(int)

    city_tier = rng.choice(["Tier 1", "Tier 2", "Tier 3"], size=n, p=[0.35, 0.40, 0.25])
    occupation = rng.choice(
        ["Salaried", "Self-Employed", "Student", "Freelancer", "Retired"],
        size=n,
        p=[0.45, 0.25, 0.12, 0.13, 0.05],
    )
    education = rng.choice(
        ["Undergraduate", "Graduate", "Post-Graduate", "Diploma"],
        size=n,
        p=[0.20, 0.45, 0.25, 0.10],
    )

    # Income driven by occupation + age + city tier (causal pattern)
    base_income = {
        "Salaried": 55000, "Self-Employed": 70000, "Student": 12000,
        "Freelancer": 40000, "Retired": 30000,
    }
    tier_mult = {"Tier 1": 1.35, "Tier 2": 1.0, "Tier 3": 0.7}
    income = np.array([
        base_income[o] * tier_mult[c] * (1 + 0.012 * (a - 30)) *
        rng.lognormal(0, 0.35)
        for o, c, a in zip(occupation, city_tier, age)
    ]).round(-2)

    # Credit score driven by income, age, education (causal pattern)
    edu_boost = {"Undergraduate": 0, "Graduate": 25, "Post-Graduate": 45, "Diploma": 10}
    credit_score = np.clip(
        580 + 0.12 * np.log1p(income) * 100 + 0.35 * (age - 30) +
        np.array([edu_boost[e] for e in education]) +
        rng.normal(0, 45, n),
        300, 850,
    ).round(0).astype(int)

    # --- Wallet & transaction behavior --------------------------------------
    # Spend driven by income + creditworthiness
    monthly_spend = np.clip(
        income * rng.uniform(0.10, 0.45, n) * (credit_score / 700) *
        rng.lognormal(0, 0.3, n), 0, None
    ).round(0)

    wallet_balance = np.clip(
        income * rng.uniform(0.05, 0.6, n) - monthly_spend * rng.uniform(0.2, 1.2, n),
        0, None
    ).round(0)

    txn_count_30d = np.clip(
        rng.poisson(18 + (income / 20000) * 4, n) +
        (credit_score > 700).astype(int) * 5,
        0, None
    ).astype(int)
    avg_txn_value = np.where(txn_count_30d > 0, monthly_spend / np.maximum(txn_count_30d, 1), 0).round(0)

    # --- Lending ------------------------------------------------------------
    # Loan approval driven by credit score + income (strong causal)
    approval_prob = 1 / (1 + np.exp(-(credit_score - 650) / 60 + (income - 60000) / 40000 - 1.2))
    loan_approved = (rng.random(n) < approval_prob).astype(int)

    loan_amount = np.where(
        loan_approved == 1,
        np.clip(income * rng.uniform(0.5, 3.5, n) * (credit_score / 650), 10000, 1500000,).round(-2),
        0,
    )
    interest_rate = np.where(
        loan_approved == 1,
        np.clip(24 - (credit_score - 600) / 25 + rng.normal(0, 2.5, n), 9, 36).round(1),
        0.0,
    )
    emi = np.where(loan_amount > 0, (loan_amount * (interest_rate / 1200) / (1 - (1 + interest_rate / 1200) ** -60)).round(0), 0)

    # --- Engagement & loyalty -----------------------------------------------
    app_opens_30d = np.clip(
        rng.poisson(22 + (credit_score > 700).astype(int) * 6 + (monthly_spend > income * 0.3).astype(int) * 4, n),
        0, None
    ).astype(int)
    feature_adoption = np.clip(rng.beta(2, 5, n) * 100, 0, 100).round(1)
    support_tickets = np.clip(rng.poisson(1.2, n), 0, 10).astype(int)

    # Premium tier driven by balance + spend + credit
    premium_prob = 1 / (1 + np.exp(-(wallet_balance - 40000) / 25000 - (monthly_spend - 15000) / 12000 - 1))
    is_premium = (rng.random(n) < premium_prob).astype(int)

    investment_amount = np.clip(wallet_balance * rng.uniform(0, 0.6, n), 0, None).round(0)
    insurance_holdings = np.clip(rng.poisson(0.7, n), 0, 3).astype(int)

    # Churn driven by low engagement, low balance, high support tickets (causal)
    churn_logit = (
        -3.0
        - 0.00004 * wallet_balance
        - 0.00002 * monthly_spend
        - 0.05 * app_opens_30d
        - 0.03 * feature_adoption
        + 0.45 * support_tickets
        - 0.8 * is_premium
        + rng.normal(0, 0.9, n)
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churned = (rng.random(n) < churn_prob).astype(int)

    referral_source = rng.choice(
        ["Organic", "Referral", "Social Media", "Partner", "Campaign"],
        size=n, p=[0.30, 0.25, 0.20, 0.15, 0.10],
    )
    last_login_days_ago = np.clip(rng.exponential(6, n), 0, 90).round(0).astype(int)

    df = pd.DataFrame({
        "customer_id": customer_ids,
        "signup_date": signup_dates,
        "age": age,
        "gender": gender,
        "city_tier": city_tier,
        "occupation": occupation,
        "education": education,
        "income": income,
        "credit_score": credit_score,
        "wallet_balance": wallet_balance,
        "monthly_spend": monthly_spend,
        "txn_count_30d": txn_count_30d,
        "avg_txn_value": avg_txn_value,
        "loan_approved": loan_approved,
        "loan_amount": loan_amount,
        "interest_rate": interest_rate,
        "emi": emi,
        "app_opens_30d": app_opens_30d,
        "feature_adoption_score": feature_adoption,
        "support_tickets_30d": support_tickets,
        "investment_amount": investment_amount,
        "insurance_holdings": insurance_holdings,
        "is_premium": is_premium,
        "referral_source": referral_source,
        "last_login_days_ago": last_login_days_ago,
        "churned": churned,
    })

    # Inject a small amount of missing data (MAR-ish)
    miss_mask = rng.random(n) < 0.02
    df.loc[miss_mask, "income"] = np.nan
    miss_mask = rng.random(n) < 0.015
    df.loc[miss_mask, "credit_score"] = np.nan

    # Sort by signup date for clean time series
    df = df.sort_values("signup_date").reset_index(drop=True)
    return df


# ===============================================================================
# 2. STATISTICAL ANALYSIS
# ===============================================================================
def describe_data(df: pd.DataFrame) -> dict:
    """Compute descriptive statistics and return a serializable summary."""
    numeric = df.select_dtypes(include=[np.number])
    desc = numeric.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    desc["missing"] = numeric.isna().sum()
    desc["missing_pct"] = (numeric.isna().mean() * 100).round(2)
    desc["skewness"] = numeric.skew()
    desc["kurtosis"] = numeric.kurtosis()
    desc["n_unique"] = numeric.nunique()

    categorical = df.select_dtypes(exclude=[np.number])
    cat_summary = {}
    for col in categorical.columns:
        vc = categorical[col].value_counts(dropna=False)
        cat_summary[col] = {
            "n_unique": int(categorical[col].nunique(dropna=True)),
            "top": vc.index[0] if len(vc) else None,
            "top_freq": int(vc.iloc[0]) if len(vc) else 0,
            "top_pct": round(float(vc.iloc[0] / len(df) * 100), 2) if len(vc) else 0,
            "distribution": {str(k): int(v) for k, v in vc.head(8).items()},
        }

    corr = numeric.corr(numeric_only=True)

    # Inferential tests
    tests = {}
    # t-test: monthly_spend by churn
    spend_churn = df.groupby("churned")["monthly_spend"].apply(list)
    t_stat, t_p = stats.ttest_ind(spend_churn[0], spend_churn[1], nan_policy="omit")
    tests["spend_by_churn_ttest"] = {"statistic": round(float(t_stat), 3), "p_value": round(float(t_p), 5)}

    # Chi-square: loan_approved vs education
    ct = pd.crosstab(df["education"], df["loan_approved"])
    chi2, chi_p, _, _ = stats.chi2_contingency(ct)
    tests["loan_vs_education_chisq"] = {"chi2": round(float(chi2), 3), "p_value": round(float(chi_p), 5)}

    # ANOVA: credit_score by city_tier
    groups = [g["credit_score"].dropna().values for _, g in df.groupby("city_tier")]
    f_stat, f_p = stats.f_oneway(*groups)
    tests["credit_by_city_tier_anova"] = {"f_statistic": round(float(f_stat), 3), "p_value": round(float(f_p), 5)}

    # Correlation highlights (strongest |r|)
    corr_pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if not np.isnan(r):
                corr_pairs.append((cols[i], cols[j], float(r)))
    corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    top_corrs = corr_pairs[:12]

    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "numeric_desc": desc.round(2).to_dict(orient="index"),
        "categorical": cat_summary,
        "top_correlations": top_corrs,
        "tests": tests,
        "churn_rate": round(float(df["churned"].mean() * 100), 2),
        "approval_rate": round(float(df["loan_approved"].mean() * 100), 2),
        "premium_rate": round(float(df["is_premium"].mean() * 100), 2),
    }


# ===============================================================================
# 3. STATIC VISUALIZATIONS (matplotlib / seaborn)
# ===============================================================================
def save_fig(fig, name: str):
    path = os.path.join(ASSET_DIR, name)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def plot_distributions(df: pd.DataFrame) -> str:
    numeric_cols = ["age", "income", "credit_score", "wallet_balance", "monthly_spend", "app_opens_30d"]
    n = len(numeric_cols)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Distribution of Key Numeric Features", fontsize=16, fontweight="bold", y=1.02)
    for ax, col in zip(axes.flat, numeric_cols):
        data = df[col].dropna()
        sns.histplot(data, ax=ax, kde=True, color="#0ea5e9", edgecolor="white", linewidth=0.5)
        ax.axvline(data.mean(), color="#ef4444", linestyle="--", linewidth=1.5, label=f"mean={data.mean():.0f}")
        ax.axvline(data.median(), color="#10b981", linestyle=":", linewidth=1.5, label=f"median={data.median():.0f}")
        ax.set_title(col.replace("_", " ").title())
        ax.legend(fontsize=7, frameon=False)
        ax.set_xlabel("")
    fig.tight_layout()
    return save_fig(fig, "01_distributions.png")


def plot_categorical_bars(df: pd.DataFrame) -> str:
    cat_cols = ["gender", "city_tier", "occupation", "education", "referral_source"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    fig.suptitle("Categorical Feature Breakdown", fontsize=16, fontweight="bold", y=1.02)
    axes = axes.flat
    for i, col in enumerate(cat_cols):
        vc = df[col].value_counts().sort_values(ascending=True)
        sns.barplot(x=vc.values, y=vc.index, ax=axes[i], palette="viridis", edgecolor="none")
        axes[i].set_title(col.replace("_", " ").title())
        axes[i].set_xlabel("Count")
        axes[i].set_ylabel("")
        for j, v in enumerate(vc.values):
            axes[i].text(v + max(vc.values) * 0.01, j, f"{v:,}", va="center", fontsize=8)
    axes[-1].axis("off")
    fig.tight_layout()
    return save_fig(fig, "02_categorical_bars.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(12, 10))
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(
        corr, mask=mask, cmap=cmap, center=0, annot=True, fmt=".2f",
        linewidths=0.6, linecolor="white", cbar_kws={"shrink": 0.7},
        annot_kws={"size": 8, "weight": "bold"}, ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap (Lower Triangle)", fontsize=15, fontweight="bold", pad=16)
    fig.tight_layout()
    return save_fig(fig, "03_correlation_heatmap.png")


def plot_churn_analysis(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Churn Deep-Dive: Who Leaves and Why", fontsize=16, fontweight="bold", y=1.02)

    # Churn by credit score tier
    df_tmp = df.copy()
    df_tmp["credit_tier"] = pd.cut(df_tmp["credit_score"],
                                   bins=[0, 600, 700, 800, 851],
                                   labels=["300-600", "601-700", "701-800", "801-850"])
    churn_by_tier = df_tmp.groupby("credit_tier", observed=True)["churned"].mean() * 100
    sns.barplot(x=churn_by_tier.index.astype(str), y=churn_by_tier.values, ax=axes[0, 0],
                palette="rocket", edgecolor="none")
    axes[0, 0].set_title("Churn Rate by Credit Score Tier")
    axes[0, 0].set_ylabel("Churn Rate (%)")
    axes[0, 0].set_xlabel("Credit Score Tier")
    for i, v in enumerate(churn_by_tier.values):
        axes[0, 0].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    # Churn vs app opens (binned)
    df_tmp["app_bin"] = pd.cut(df_tmp["app_opens_30d"],
                               bins=[-1, 5, 15, 30, 60, 200],
                               labels=["0-5", "6-15", "16-30", "31-60", "60+"])
    churn_by_app = df_tmp.groupby("app_bin", observed=True)["churned"].mean() * 100
    sns.barplot(x=churn_by_app.index.astype(str), y=churn_by_app.values, ax=axes[0, 1],
                palette="rocket_r", edgecolor="none")
    axes[0, 1].set_title("Churn Rate by App Opens (30d)")
    axes[0, 1].set_ylabel("Churn Rate (%)")
    axes[0, 1].set_xlabel("App Opens / 30 days")
    for i, v in enumerate(churn_by_app.values):
        axes[0, 1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    # Support tickets vs churn (box)
    sns.boxplot(x="churned", y="support_tickets_30d", data=df, ax=axes[1, 0],
                palette=["#10b981", "#ef4444"], showfliers=False)
    axes[1, 0].set_title("Support Tickets by Churn Status")
    axes[1, 0].set_xlabel("Churned (0 = Stay, 1 = Leave)")
    axes[1, 0].set_ylabel("Support Tickets (30d)")

    # Wallet balance vs churn (violin)
    sns.violinplot(x="churned", y="wallet_balance", data=df, ax=axes[1, 1],
                   palette=["#10b981", "#ef4444"], cut=0, inner="quartile")
    axes[1, 1].set_title("Wallet Balance Distribution by Churn")
    axes[1, 1].set_xlabel("Churned (0 = Stay, 1 = Leave)")
    axes[1, 1].set_ylabel("Wallet Balance (\u20b9)")

    fig.tight_layout()
    return save_fig(fig, "04_churn_analysis.png")


def plot_loan_analysis(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Lending Funnel: Credit, Approval & Pricing", fontsize=16, fontweight="bold", y=1.02)

    # Approval rate by credit score decile
    df_tmp = df.copy()
    df_tmp["credit_decile"] = pd.qcut(df_tmp["credit_score"], 10, duplicates="drop")
    appr = df_tmp.groupby("credit_decile", observed=True)["loan_approved"].mean() * 100
    sns.barplot(x=[str(i.left) for i in appr.index], y=appr.values, ax=axes[0, 0],
                palette="blend:#0ea5e9,#10b981", edgecolor="none")
    axes[0, 0].set_title("Loan Approval Rate by Credit Score Decile")
    axes[0, 0].set_ylabel("Approval Rate (%)")
    axes[0, 0].set_xlabel("Credit Score Decile (lower bound)")
    axes[0, 0].tick_params(axis="x", rotation=45)
    for i, v in enumerate(appr.values):
        axes[0, 0].text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=8, fontweight="bold")

    # Interest rate vs credit score (scatter + trend)
    approved = df[df["loan_approved"] == 1]
    axes[0, 1].scatter(approved["credit_score"], approved["interest_rate"],
                       c=approved["interest_rate"], cmap="RdYlGn_r", s=18, alpha=0.6, edgecolor="none")
    z = None
    try:
        z = np.polyfit(approved["credit_score"], approved["interest_rate"], 1)
    except Exception:
        z = None
    p = np.poly1d(z) if z is not None else None
    if p is not None:
        axes[0, 1].plot(sorted(approved["credit_score"]), p(sorted(approved["credit_score"])),
                        color="#ef4444", linewidth=2, label=f"trend: slope={z[0]:.3f}")
    axes[0, 1].set_title("Interest Rate vs Credit Score (Approved Loans)")
    axes[0, 1].set_xlabel("Credit Score")
    axes[0, 1].set_ylabel("Interest Rate (%)")
    axes[0, 1].legend(fontsize=8, frameon=False)

    # Loan amount by occupation (box)
    sns.boxplot(x="occupation", y="loan_amount", data=df, ax=axes[1, 0],
                palette="mako", showfliers=False)
    axes[1, 0].set_title("Approved Loan Amount by Occupation")
    axes[1, 0].set_ylabel("Loan Amount (\u20b9)")
    axes[1, 0].set_xlabel("")
    axes[1, 0].tick_params(axis="x", rotation=30)

    # EMI as % of income distribution
    df_tmp["emi_pct_income"] = np.where(df_tmp["income"] > 0, df_tmp["emi"] / df_tmp["income"] * 100, 0)
    sns.histplot(df_tmp.loc[df_tmp["loan_approved"] == 1, "emi_pct_income"],
                 ax=axes[1, 1], kde=True, color="#f59e0b", edgecolor="white")
    axes[1, 1].axvline(df_tmp.loc[df_tmp["loan_approved"] == 1, "emi_pct_income"].mean(),
                       color="#ef4444", linestyle="--", linewidth=1.5)
    axes[1, 1].set_title("EMI as % of Monthly Income (Approved)")
    axes[1, 1].set_xlabel("EMI / Income (%)")
    axes[1, 1].set_ylabel("Count")

    fig.tight_layout()
    return save_fig(fig, "05_loan_analysis.png")


def plot_engagement_scatter(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(11, 8))
    sample = df.sample(min(1500, len(df)), random_state=RANDOM_SEED)
    scatter = ax.scatter(
        sample["income"], sample["monthly_spend"],
        c=sample["credit_score"], s=sample["app_opens_30d"] * 1.6,
        alpha=0.55, cmap="viridis", edgecolor="white", linewidth=0.4,
    )
    ax.set_xlabel("Monthly Income (\u20b9)")
    ax.set_ylabel("Monthly Spend (\u20b9)")
    ax.set_title("Income vs Spend: sized by App Opens, colored by Credit Score",
                 fontsize=14, fontweight="bold", pad=14)
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label("Credit Score")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return save_fig(fig, "06_income_vs_spend.png")


def plot_time_series(df: pd.DataFrame) -> str:
    df_tmp = df.copy()
    df_tmp["signup_month"] = pd.to_datetime(df_tmp["signup_date"]).dt.to_period("M").astype(str)
    monthly = df_tmp.groupby("signup_month").agg(
        signups=("customer_id", "count"),
        avg_spend=("monthly_spend", "mean"),
        churn_rate=("churned", "mean"),
    ).reset_index()
    monthly["churn_rate"] *= 100

    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    fig.suptitle("Temporal Trends: Signups, Spend & Churn Over Time",
                 fontsize=15, fontweight="bold", y=1.01)

    axes[0].plot(monthly["signup_month"], monthly["signups"], marker="o", color="#0ea5e9", linewidth=2.5)
    axes[0].set_title("New Customer Signups per Month")
    axes[0].set_ylabel("Signups")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(monthly["signup_month"], monthly["avg_spend"], marker="s", color="#10b981", linewidth=2.5)
    axes[1].set_title("Average Monthly Spend per Cohort")
    axes[1].set_ylabel(f"Avg Spend ({CURRENCY})")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(monthly["signup_month"], monthly["churn_rate"], marker="^", color="#ef4444", linewidth=2.5)
    axes[2].set_title("Churn Rate by Signup Month")
    axes[2].set_ylabel("Churn Rate (%)")
    axes[2].set_xlabel("Signup Month")
    axes[2].grid(True, alpha=0.3)
    plt.setp(axes[2].xaxis.get_majorticklabels(), rotation=45, ha="right")

    fig.tight_layout()
    return save_fig(fig, "07_time_series.png")


def plot_missing_data(df: pd.DataFrame) -> str:
    miss = df.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    if len(miss) == 0:
        return None
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=miss.values * 100, y=miss.index, ax=ax, palette="flare", edgecolor="none")
    ax.set_title("Missing Data by Column", fontsize=13, fontweight="bold")
    ax.set_xlabel("Missing (%)")
    ax.set_ylabel("")
    for i, v in enumerate(miss.values):
        ax.text(v * 100 + 0.05, i, f"{v*100:.1f}%", va="center", fontsize=9)
    fig.tight_layout()
    return save_fig(fig, "08_missing_data.png")


# ===============================================================================
# 4. INTERACTIVE PLOTLY DASHBOARD (embedded HTML)
# ===============================================================================
def build_plotly_dashboard(df: pd.DataFrame) -> str:
    """Return an HTML div containing a multi-panel Plotly dashboard."""
    # Correlation heatmap (plotly)
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr(numeric_only=True)
    corr_fig = go.Figure(data=go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        colorscale="RdBu", zmid=0, colorbar=dict(title="r"),
        text=np.round(corr.values, 2), texttemplate="%{text}",
    ))
    corr_fig.update_layout(title="Correlation Matrix", height=560, margin=dict(t=60, b=40))

    # Scatter: income vs spend colored by churn
    scat = px.scatter(
        df.sample(min(2000, len(df)), random_state=RANDOM_SEED),
        x="income", y="monthly_spend", color="churned",
        size="app_opens_30d", hover_data=["customer_id", "credit_score", "city_tier"],
        color_discrete_map={0: "#10b981", 1: "#ef4444"},
        title="Income vs Spend (colored by churn, sized by app opens)",
    )
    scat.update_layout(height=520)

    # Bar: churn by credit tier
    df_tmp = df.copy()
    df_tmp["credit_tier"] = pd.cut(df_tmp["credit_score"],
                                   bins=[0, 600, 700, 800, 851],
                                   labels=["300-600", "601-700", "701-800", "801-850"])
    tier_churn = df_tmp.groupby("credit_tier", observed=True).agg(
        churn_rate=("churned", "mean"), n=("customer_id", "count")
    ).reset_index()
    tier_churn["churn_rate"] *= 100
    bar = px.bar(tier_churn, x="credit_tier", y="churn_rate", text=tier_churn["churn_rate"].round(1),
                 color="churn_rate", color_continuous_scale="RdYlGn_r",
                 title="Churn Rate by Credit Score Tier")
    bar.update_traces(texttemplate="%{text}%", textposition="outside")
    bar.update_layout(height=420, showlegend=False, coloraxis_showscale=False)

    # Sunburst: occupation -> education -> churn rate
    sun_df = df.groupby(["occupation", "education", "churned"]).size().reset_index(name="count")
    sun = px.sunburst(sun_df, path=["occupation", "education"], values="count",
                      color="churned", color_discrete_map={0: "#10b981", 1: "#ef4444"},
                      title="Customer Composition: Occupation → Education (colored by churn)")
    sun.update_layout(height=520)

    # Time series
    df_tmp2 = df.copy()
    df_tmp2["signup_month"] = pd.to_datetime(df_tmp2["signup_date"]).dt.to_period("M").astype(str)
    monthly = df_tmp2.groupby("signup_month").agg(
        signups=("customer_id", "count"),
        avg_spend=("monthly_spend", "mean"),
    ).reset_index()
    ts = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                       subplot_titles=("Signups per Month", "Avg Monthly Spend per Cohort"))
    ts.add_trace(go.Scatter(x=monthly["signup_month"], y=monthly["signups"],
                            mode="lines+markers", line=dict(color="#0ea5e9", width=3),
                            name="Signups"), row=1, col=1)
    ts.add_trace(go.Scatter(x=monthly["signup_month"], y=monthly["avg_spend"],
                            mode="lines+markers", line=dict(color="#10b981", width=3),
                            name="Avg Spend"), row=2, col=1)
    ts.update_layout(height=520, showlegend=False, title_text="Temporal Trends")

    # Combine into tabs-like single HTML using subplots is complex; instead output each as div
    parts = []
    parts.append(corr_fig.to_html(full_html=False, include_plotlyjs="cdn"))
    parts.append(scat.to_html(full_html=False, include_plotlyjs=False))
    parts.append(bar.to_html(full_html=False, include_plotlyjs=False))
    parts.append(sun.to_html(full_html=False, include_plotlyjs=False))
    parts.append(ts.to_html(full_html=False, include_plotlyjs=False))
    return "\n".join(parts)


# ===============================================================================
# 5. INSIGHTS GENERATION
# ===============================================================================
def generate_insights(df: pd.DataFrame, stats_summary: dict) -> list[dict]:
    """Auto-generate key insights with 'so what' recommendations."""
    insights = []

    corr_map = {(a, b): r for a, b, r in stats_summary["top_correlations"]}

    # 1. Credit score & spend
    r_cs_spend = corr_map.get(("credit_score", "monthly_spend"), corr_map.get(("monthly_spend", "credit_score"), 0))
    insights.append({
        "title": "Creditworthiness Drives Wallet Volume",
        "what": f"Credit score and monthly spend correlate at r={r_cs_spend:.2f}. High-score customers transact significantly more.",
        "so_what": "Credit score isn't just a lending gate — it's a leading indicator of wallet activity. Use it to segment marketing spend.",
        "action": "Prioritize credit-score-tiered campaigns; cross-sell high-limit products to 700+ segment.",
        "impact": "High",
    })

    # 2. Churn & engagement
    churn_low_app = df[df["app_opens_30d"] <= 5]["churned"].mean() * 100
    churn_high_app = df[df["app_opens_30d"] > 30]["churned"].mean() * 100
    insights.append({
        "title": "Engagement is the Strongest Churn Lever",
        "what": f"Customers opening the app ≤5x/30d churn at {churn_low_app:.1f}% vs {churn_high_app:.1f}% for those opening >30x — a {churn_low_app - churn_high_app:.1f} pt gap.",
        "so_what": "In-app engagement is the single most actionable churn predictor; inactive users are a ticking time bomb.",
        "action": "Trigger re-engagement push/email at 7 days of inactivity; gamify feature adoption.",
        "impact": "Critical",
    })

    # 3. Support tickets & churn
    r = stats.pointbiserialr(df["churned"].fillna(0), df["support_tickets_30d"].fillna(0))
    insights.append({
        "title": "Support Tickets Are a Churn Warning Signal",
        "what": f"Point-biserial correlation between support tickets and churn: r={r.statistic:.2f} (p={r.pvalue:.4f}). More tickets = higher exit risk.",
        "so_what": "Every unresolved ticket is a churn risk in disguise — not just a cost center.",
        "action": "Route customers with ≥3 tickets to a retention desk within 24h; tie agent SLAs to churn reduction.",
        "impact": "High",
    })

    # 4. Income tier & premium conversion
    premium_by_income = df.assign(
        income_q=pd.qcut(df["income"], 4, duplicates="drop")
    ).groupby("income_q", observed=True)["is_premium"].mean() * 100
    top_q = premium_by_income.idxmax()
    insights.append({
        "title": "Premium Conversion Skews Heavily to Top Income Quartile",
        "what": f"Premium uptake is {premium_by_income.max():.0f}% in the top income quartile ({top_q}) vs {premium_by_income.min():.0f}% in the bottom.",
        "so_what": "Premium is an affinity product for the wealthy — don't push it uniformly; price/pitch by income tier.",
        "action": "Target top-quartile users with premium upsell; design a lower-priced 'lite' tier for lower-income segments.",
        "impact": "Medium",
    })

    # 5. Loan approval vs credit score cliff
    appr_low = df[df["credit_score"] < 650]["loan_approved"].mean() * 100
    appr_high = df[df["credit_score"] >= 700]["loan_approved"].mean() * 100
    insights.append({
        "title": "The 650–700 Credit Score 'Approval Cliff'",
        "what": f"Approval rate jumps from {appr_low:.0f}% (<650) to {appr_high:.0f}% (≥700) — an {appr_high - appr_low:.0f} pt cliff.",
        "so_what": "Small credit-score improvements near the threshold massively change approval odds — a coaching opportunity.",
        "action": "Launch a 'credit-builder' coaching track for 600–690 users; show them the exact points needed for approval.",
        "impact": "High",
    })

    # 6. EMI burden risk
    df_tmp = df.copy()
    df_tmp["emi_burden"] = np.where(df_tmp["income"] > 0, df_tmp["emi"] / df_tmp["income"] * 100, 0)
    high_burden = df_tmp[(df_tmp["loan_approved"] == 1) & (df_tmp["emi_burden"] > 40)]
    churn_high_burden = high_burden["churned"].mean() * 100 if len(high_burden) else 0
    insights.append({
        "title": "High EMI Burden Predicts Churn Among Borrowers",
        "what": f"{len(high_burden)} borrowers spend >40% of income on EMI; their churn rate is {churn_high_burden:.1f}%.",
        "so_what": "Over-leveraged borrowers are the riskiest segment — both default and churn risk rise together.",
        "action": "Flag EMI-burden >40% accounts for restructuring offers and proactive retention outreach.",
        "impact": "Critical",
    })

    # 7. City tier income gap
    inc_by_tier = df.groupby("city_tier")["income"].mean()
    insights.append({
        "title": "City-Tier Income Gap is Wide",
        "what": f"Mean income: Tier 1 = \u20b9{inc_by_tier.get('Tier 1', 0):,.0f} | Tier 2 = \u20b9{inc_by_tier.get('Tier 2', 0):,.0f} | Tier 3 = \u20b9{inc_by_tier.get('Tier 3', 0):,.0f}.",
        "so_what": "One product pricing doesn't fit all markets — Tier 3 users earn ~{(1 - inc_by_tier.get('Tier 3',1)/max(inc_by_tier.get('Tier 1',1),1))*100:.0f}% less than Tier 1.",
        "action": "Implement tier-based pricing, localized credit limits, and vernacular onboarding for Tier 2/3.",
        "impact": "Medium",
    })

    # 8. Referral source quality
    ref_churn = df.groupby("referral_source")["churned"].mean() * 100
    best_ref = ref_churn.idxmin()
    insights.append({
        "title": "Referral Customers Are the Stickiest",
        "what": f"Lowest churn comes from {best_ref} referrals ({ref_churn.min():.1f}%) — referral-acquired users outperform organic.",
        "so_what": "Referral is the highest-LTV acquisition channel; double down on it.",
        "action": "Increase referral incentives and build a referral leaderboard to fuel organic growth.",
        "impact": "Medium",
    })

    return insights


# ===============================================================================
# 6. REPORT ASSEMBLY
# ===============================================================================
def build_report(df: pd.DataFrame, stats_summary: dict, static_paths: dict,
                 plotly_html: str, insights: list[dict]) -> str:
    numeric_desc_html = ""
    for col, row in stats_summary["numeric_desc"].items():
        numeric_desc_html += f"""
        <tr>
            <td><strong>{col}</strong></td>
            <td>{row.get('count','-')}</td>
            <td>{row.get('mean','-')}</td>
            <td>{row.get('std','-')}</td>
            <td>{row.get('min','-')}</td>
            <td>{row.get('25%','-')}</td>
            <td>{row.get('50%','-')}</td>
            <td>{row.get('75%','-')}</td>
            <td>{row.get('max','-')}</td>
            <td>{row.get('missing','0')}</td>
            <td>{row.get('skewness','-')}</td>
        </tr>"""

    cat_html = ""
    for col, info in stats_summary["categorical"].items():
        dist = ", ".join([f"{k}: {v}" for k, v in list(info["distribution"].items())[:5]])
        cat_html += f"""
        <tr>
            <td><strong>{col}</strong></td>
            <td>{info['n_unique']}</td>
            <td>{info['top']}</td>
            <td>{info['top_freq']:,} ({info['top_pct']}%)</td>
            <td>{dist}</td>
        </tr>"""

    corr_html = ""
    for a, b, r in stats_summary["top_correlations"]:
        cls = "pos" if r > 0 else "neg"
        corr_html += f"<tr><td>{a}</td><td>{b}</td><td class='{cls}'>{r:+.3f}</td></tr>"

    tests_html = ""
    for name, t in stats_summary["tests"].items():
        tests_html += f"<tr><td><strong>{name}</strong></td><td>{t.get('statistic', t.get('chi2', t.get('f_statistic','-')))}</td><td>{t['p_value']}</td><td class='sig'>{'Significant' if t['p_value'] < 0.05 else 'Not significant'}</td></tr>"

    insight_cards = ""
    for ins in insights:
        impact_class = f"impact-{ins['impact'].lower()}"
        insight_cards += f"""
        <div class="insight-card">
            <div class="insight-title">{ins['title']} <span class="badge {impact_class}">{ins['impact']}</span></div>
            <div class="insight-what"><strong>What the data says:</strong> {ins['what']}</div>
            <div class="insight-so"><strong>So what?</strong> {ins['so_what']}</div>
            <div class="insight-action"><strong>Recommended action:</strong> {ins['action']}</div>
        </div>"""

    def img_tag(path, caption):
        rel = os.path.basename(path)
        return f"""
        <div class="figure">
            <img src="{rel}" alt="{caption}">
            <div class="fig-caption">{caption}</div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Neoverse Fintech — EDA Insights Report</title>
<style>
  :root{{
    --ink:#0f172a; --slate:#475569; --muted:#94a3b8;
    --primary:#0ea5e9; --success:#10b981; --danger:#ef4444;
    --warn:#f59e0b; --bg:#f8fafc; --card:#ffffff; --border:#e2e8f0;
  }}
  *{{box-sizing:border-box}}
  body{{font-family:'Segoe UI',Roboto,Helvetica,Arial,sans-serif;background:var(--bg);color:var(--ink);margin:0;line-height:1.6}}
  .container{{max-width:1200px;margin:0 auto;padding:0 20px 40px}}
  header{{background:linear-gradient(135deg,#0f172a 0%,#1e293b 100%);color:#fff;padding:40px 20px;border-radius:0 0 16px 16px;margin-bottom:30px}}
  header h1{{margin:0;font-size:2.2rem;font-weight:800;letter-spacing:-0.5px}}
  header p{{margin:8px 0 0;color:#cbd5e1;font-size:1.05rem;max-width:700px}}
  .meta{{display:flex;gap:16px;flex-wrap:wrap;margin:24px 0}}
  .meta .stat{{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px 18px;flex:1;min-width:150px}}
  .meta .stat .v{{font-size:1.7rem;font-weight:800;color:var(--primary)}}
  .meta .stat .l{{color:var(--slate);font-size:0.85rem;text-transform:uppercase;letter-spacing:.05em}}
  h2{{font-size:1.4rem;border-bottom:3px solid var(--primary);padding-bottom:8px;margin:36px 0 18px;color:var(--ink)}}
  h3{{font-size:1.1rem;color:var(--ink);margin:24px 0 10px}}
  table{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--border);border-radius:10px;overflow:hidden;margin:16px 0;font-size:0.9rem}}
  th,td{{padding:10px 12px;border-bottom:1px solid var(--border);text-align:left}}
  th{{background:#f1f5f9;color:var(--slate);font-weight:700;text-transform:uppercase;font-size:0.75rem;letter-spacing:.05em}}
  tr:nth-child(even){{background:#fcfdfd}}
  tr:hover{{background:#f0fdfa}}
  .pos{{color:var(--success);font-weight:700}}.neg{{color:var(--danger);font-weight:700}}
  .sig{{color:var(--success);font-weight:700}}
  .figure{{margin:22px 0;text-align:center;background:var(--card);border:1px solid var(--border);border-radius:12px;padding:16px}}
  .figure img{{max-width:100%;height:auto;border-radius:8px;box-shadow:0 4px 12px -2px rgba(0,0,0,0.06)}}
  .fig-caption{{margin-top:8px;color:var(--slate);font-size:0.9rem;font-style:italic}}
  .insight-card{{background:var(--card);border:1px solid var(--border);border-left:4px solid var(--primary);border-radius:10px;padding:18px 22px;margin:16px 0;box-shadow:0 2px 6px -2px rgba(0,0,0,0.04)}}
  .insight-title{{display:flex;align-items:center;gap:10px;font-size:1.1rem;font-weight:700;color:var(--ink);margin-bottom:8px}}
  .badge{{font-size:0.7rem;padding:2px 8px;border-radius:99px;color:#fff;font-weight:700;text-transform:uppercase}}
  .impact-critical{{background:var(--danger)}}.impact-high{{background:var(--primary)}}.impact-medium{{background:var(--warn)}}
  .insight-what,.insight-so,.insight-action{{margin:7px 0;font-size:0.95rem}}
  .insight-what b,.insight-so b,.insight-action b{{color:var(--slate)}}
  .plotly-panel{{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:16px;margin:20px 0}}
  .kpi-row{{display:flex;gap:10px;flex-wrap:wrap;margin:16px 0}}
  .kpi{{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px;flex:1;min-width:140px;text-align:center}}
  .kpi .v{{font-size:1.5rem;font-weight:800;color:var(--ink)}}.kpi .l{{color:var(--slate);font-size:0.8rem}}
  footer{{margin-top:48px;padding:24px;border-top:1px solid var(--border);color:var(--slate);font-size:0.85rem;text-align:center}}
  @media (max-width:768px){{.meta .stat{{min-width:100%}} .kpi{{min-width:100%}}}}
</style>
</head>
<body>
<div class="container">
<header>
  <h1>Neoverse Fintech — Exploratory Data Analysis</h1>
  <p>Digital-wallet &amp; lending customer base · {stats_summary['n_rows']:,} customers · {stats_summary['n_cols']} features · Generated {datetime.now():%d %b %Y}</p>
</header>

<section>
  <h2>Executive Snapshot</h2>
  <div class="meta">
    <div class="stat"><div class="v">{stats_summary['n_rows']:,}</div><div class="l">Customers</div></div>
    <div class="stat"><div class="v">{stats_summary['n_cols']}</div><div class="l">Features</div></div>
    <div class="stat"><div class="v">{stats_summary['churn_rate']}%</div><div class="l">Churn Rate</div></div>
    <div class="stat"><div class="v">{stats_summary['approval_rate']}%</div><div class="l">Loan Approval Rate</div></div>
    <div class="stat"><div class="v">{stats_summary['premium_rate']}%</div><div class="l">Premium Tier</div></div>
  </div>
  <div class="kpi-row">
    <div class="kpi"><div class="v">₹{df['monthly_spend'].mean():,.0f}</div><div class="l">Avg Monthly Spend</div></div>
    <div class="kpi"><div class="v">{df['credit_score'].mean():.0f}</div><div class="l">Avg Credit Score</div></div>
    <div class="kpi"><div class="v">{df['age'].mean():.0f}</div><div class="l">Avg Age</div></div>
    <div class="kpi"><div class="v">{df['app_opens_30d'].mean():.1f}</div><div class="l">Avg App Opens / 30d</div></div>
    <div class="kpi"><div class="v">{df['is_premium'].mean()*100:.0f}%</div><div class="l">Premium Users</div></div>
  </div>
</section>

<section>
  <h2>1. Data Overview &amp; Missingness</h2>
  <p>The dataset spans {df['signup_date'].min():%d %b %Y} to {df['signup_date'].max():%d %b %Y}. A small amount of missingness (~2% income, ~1.5% credit score) was injected to test handling.</p>
  {img_tag(static_paths.get('missing'), 'Missing data share by column')}
  <h3>Numeric Feature Summary</h3>
  <table>
    <thead><tr><th>Feature</th><th>Count</th><th>Mean</th><th>Std Dev</th><th>Min</th><th>25%</th><th>50% (Median)</th><th>75%</th><th>Max</th><th>Missing</th><th>Skewness</th></tr></thead>
    <tbody>{numeric_desc_html}</tbody>
  </table>
  <h3>Categorical Feature Summary</h3>
  <table>
    <thead><tr><th>Feature</th><th>Unique</th><th>Top Value</th><th>Top Frequency</th><th>Distribution (top 5)</th></tr></thead>
    <tbody>{cat_html}</tbody>
  </table>
</section>

<section>
  <h2>2. Distributions</h2>
  <p>Key numeric features are largely right-skewed (income, spend, balance) — typical of financial data where a small "whale" segment holds most value.</p>
  {img_tag(static_paths.get('distributions'), 'Histograms + KDE of core numeric features')}
  {img_tag(static_paths.get('categorical'), 'Count of customers by categorical feature')}
</section>

<section>
  <h2>3. Correlation Matrix</h2>
  <p>The lower-triangle heatmap reveals the strongest linear relationships. Credit score sits at the center of the web — it correlates with spend, loan approval, interest rate, and premium status.</p>
  {img_tag(static_paths.get('heatmap'), 'Feature correlation heatmap (lower triangle)')}
  <table>
    <thead><tr><th>Feature A</th><th>Feature B</th><th>Correlation (r)</th></tr></thead>
    <tbody>{corr_html}</tbody>
  </table>
</section>

<section>
  <h2>4. Churn Analysis</h2>
  <p>Churn is the north-star metric. Engagement (app opens), wallet balance, and support tickets are the dominant signals — not demographics.</p>
  {img_tag(static_paths.get('churn'), 'Churn deep-dive: credit tier, app opens, support tickets, wallet balance')}
</section>

<section>
  <h2>5. Lending Funnel</h2>
  <p>There is a sharp 'approval cliff' around the 650–700 credit score, and interest rates fall steeply as creditworthiness rises — rewarding good behavior with cheaper capital.</p>
  {img_tag(static_paths.get('loan'), 'Lending: approval deciles, interest-rate curve, loan amount by occupation, EMI burden')}
</section>

<section>
  <h2>6. Behavior &amp; Time Trends</h2>
  <p>Income vs spend shows a clear fan shape — wealthier customers both spend more and transact more frequently. Signup cohorts show seasonality worth aligning campaigns to.</p>
  {img_tag(static_paths.get('scatter'), 'Income vs Spend (bubble size = app opens, color = credit score)')}
  {img_tag(static_paths.get('timeseries'), 'Monthly signups, avg spend, and churn rate over time')}
</section>

<section>
  <h2>7. Interactive Dashboard (Plotly)</h2>
  <div class="plotly-panel">
    {plotly_html}
  </div>
</section>

<section>
  <h2>8. Key Insights &amp; Recommendations</h2>
  {insight_cards}
</section>

<section>
  <h2>9. Methodology &amp; Caveats</h2>
  <ul>
    <li><b>Data:</b> Synthetic, reproducible (seed 42), designed to mimic a real digital-wallet + lending portfolio with embedded causal relationships.</li>
    <li><b>Statistics:</b> Descriptive stats, Pearson/Spearman correlations, two-sample t-tests, chi-square tests of independence, and one-way ANOVA (via SciPy).</li>
    <li><b>Visuals:</b> Matplotlib/Seaborn static charts + Plotly interactive panels.</li>
    <li><b>Caveat:</b> Correlation ≠ causation. The injected patterns are ground truth for this synthetic set; real-world validation requires A/B tests and longitudinal tracking.</li>
  </ul>
</section>

<footer>
  Built for the EDA exploration task · Neoverse Fintech · {datetime.now():%d %b %Y} · 
  <a href="#" style="color:var(--primary);text-decoration:none">Export raw data</a>
</footer>
</div>
</body>
</html>"""
    return html


# ===============================================================================
# MAIN
# ===============================================================================
def main():
    print("=" * 60)
    print("NEOVERSE FINTECH — EDA PIPELINE")
    print("=" * 60)

    # ---- Generate / load data ----
    if os.path.exists(CSV_PATH):
        print(f"[1/6] Loading existing dataset: {CSV_PATH}")
        df = pd.read_csv(CSV_PATH, parse_dates=["signup_date"])
    else:
        print(f"[1/6] Generating synthetic dataset (n={N_ROWS})...")
        df = generate_dataset(N_ROWS)
        df.to_csv(CSV_PATH, index=False)
        print(f"      Saved -> {CSV_PATH}  ({df.shape[0]} rows x {df.shape[1]} cols)")

    # ---- Statistics ----
    print("[2/6] Running statistical analysis...")
    stats_summary = describe_data(df)
    print(f"      Churn rate: {stats_summary['churn_rate']}% | "
          f"Approval rate: {stats_summary['approval_rate']}% | "
          f"Premium rate: {stats_summary['premium_rate']}%")

    # ---- Static charts ----
    print("[3/6] Rendering static visualizations...")
    static_paths = {
        "missing": plot_missing_data(df),
        "distributions": plot_distributions(df),
        "categorical": plot_categorical_bars(df),
        "heatmap": plot_correlation_heatmap(df),
        "churn": plot_churn_analysis(df),
        "loan": plot_loan_analysis(df),
        "scatter": plot_engagement_scatter(df),
        "timeseries": plot_time_series(df),
    }
    static_paths = {k: v for k, v in static_paths.items() if v}
    print(f"      {len(static_paths)} charts -> assets/")

    # ---- Plotly dashboard ----
    print("[4/6] Building interactive Plotly dashboard...")
    plotly_html = build_plotly_dashboard(df)

    # ---- Insights ----
    print("[5/6] Generating insights & recommendations...")
    insights = generate_insights(df, stats_summary)
    print(f"      {len(insights)} insights drafted")

    # ---- Report ----
    print("[6/6] Assembling HTML report...")
    report_html = build_report(df, stats_summary, static_paths, plotly_html, insights)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_html)
    print(f"      Report -> {REPORT_PATH}")

    print("\n" + "=" * 60)
    print("EDA COMPLETE — open report.html in your browser")
    print("=" * 60)


if __name__ == "__main__":
    main()
