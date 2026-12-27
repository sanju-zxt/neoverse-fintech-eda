"""
NEOVERSE FINTECH — INTERACTIVE EDA DASHBOARD (Streamlit)
Run:  streamlit run streamlit_app.py
"""

import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(page_title="Neoverse Fintech EDA", page_icon="💳", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "neoverse_customers.csv")

# ---------------------------------------------------------------- load data ---
@st.cache_data
def load_data():
    df = pd.read_csv(CSV_PATH, parse_dates=["signup_date"])
    return df

df = load_data()

# ---------------------------------------------------------------- sidebar ---
st.sidebar.title("🔎 Filters")
st.sidebar.caption(f"{len(df):,} customers")

city = st.sidebar.multiselect("City Tier", options=sorted(df["city_tier"].unique()),
                              default=sorted(df["city_tier"].unique()))
occupation = st.sidebar.multiselect("Occupation", options=sorted(df["occupation"].unique()),
                                    default=sorted(df["occupation"].unique()))
education = st.sidebar.multiselect("Education", options=sorted(df["education"].unique()),
                                   default=sorted(df["education"].unique()))
churn = st.sidebar.multiselect("Churned", options=[0, 1], default=[0, 1],
                               format_func=lambda x: "Stay" if x == 0 else "Leave")
credit_range = st.sidebar.slider("Credit Score", int(df["credit_score"].min()),
                                 int(df["credit_score"].max()),
                                 (int(df["credit_score"].min()), int(df["credit_score"].max())))
income_range = st.sidebar.slider("Monthly Income (₹)", int(df["income"].min()),
                                 int(df["income"].max()),
                                 (int(df["income"].min()), int(df["income"].max())))

mask = (
    df["city_tier"].isin(city)
    & df["occupation"].isin(occupation)
    & df["education"].isin(education)
    & df["churned"].isin(churn)
    & df["credit_score"].between(*credit_range)
    & df["income"].between(*income_range)
)
d = df[mask].copy()

# ---------------------------------------------------------------- KPIs -------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Customers", f"{len(d):,}")
k2.metric("Churn Rate", f"{d['churned'].mean()*100:.1f}%",
          delta=f"{(d['churned'].mean()-df['churned'].mean())*100:+.1f} pts vs all")
k3.metric("Avg Credit Score", f"{d['credit_score'].mean():.0f}")
k4.metric("Avg Monthly Spend", f"₹{d['monthly_spend'].mean():,.0f}")
k5.metric("Loan Approval", f"{d['loan_approved'].mean()*100:.0f}%")

st.divider()

# ---------------------------------------------------------------- charts -----
c1, c2 = st.columns(2)

with c1:
    st.subheader("Churn by Credit Score Tier")
    d2 = d.copy()
    d2["tier"] = pd.cut(d2["credit_score"], bins=[0, 600, 700, 800, 851],
                        labels=["300-600", "601-700", "701-800", "801-850"])
    tier = d2.groupby("tier", observed=True).agg(
        churn=("churned", "mean"), n=("customer_id", "count")).reset_index()
    tier["churn"] = tier["churn"] * 100
    fig = px.bar(tier, x="tier", y="churn", text=tier["churn"].round(1),
                 color="churn", color_continuous_scale="RdYlGn_r",
                 labels={"tier": "Credit Score Tier", "churn": "Churn Rate (%)"})
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(showlegend=False, coloraxis_showscale=False, height=380,
                      margin=dict(t=20, b=40))
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.subheader("Income vs Spend (colored by churn)")
    sample = d.sample(min(1500, len(d)), random_state=42) if len(d) > 1500 else d
    fig = px.scatter(sample, x="income", y="monthly_spend", color="churned",
                     size="app_opens_30d", hover_data=["customer_id", "credit_score", "city_tier"],
                     color_discrete_map={0: "#10b981", 1: "#ef4444"},
                     labels={"income": "Monthly Income (₹)", "monthly_spend": "Monthly Spend (₹)",
                             "churned": "Churned"})
    fig.update_layout(height=380, margin=dict(t=20, b=40),
                      legend_title_text="Churned")
    st.plotly_chart(fig, use_container_width=True)

c3, c4 = st.columns(2)

with c3:
    st.subheader("Support Tickets vs Churn")
    fig = px.box(d, x="churned", y="support_tickets_30d", color="churned",
                 color_discrete_map={0: "#10b981", 1: "#ef4444"},
                 labels={"churned": "Churned", "support_tickets_30d": "Support Tickets (30d)"},
                 category_orders={"churned": [0, 1]})
    fig.update_layout(showlegend=False, height=380, margin=dict(t=20, b=40))
    st.plotly_chart(fig, use_container_width=True)

with c4:
    st.subheader("Occupation → Education Sunburst")
    sun = d.groupby(["occupation", "education", "churned"]).size().reset_index(name="count")
    fig = px.sunburst(sun, path=["occupation", "education"], values="count",
                      color="churned", color_discrete_map={0: "#10b981", 1: "#ef4444"},
                      labels={"churned": "Churned"})
    fig.update_layout(height=380, margin=dict(t=20, b=40))
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Time Series: Signups & Avg Spend per Cohort")
d["signup_month"] = pd.to_datetime(d["signup_date"]).dt.to_period("M").astype(str)
monthly = d.groupby("signup_month").agg(
    signups=("customer_id", "count"), avg_spend=("monthly_spend", "mean")).reset_index()
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                    subplot_titles=("Signups per Month", "Avg Monthly Spend (₹)"))
fig.add_trace(go.Scatter(x=monthly["signup_month"], y=monthly["signups"],
                         mode="lines+markers", line=dict(color="#0ea5e9", width=3),
                         name="Signups"), row=1, col=1)
fig.add_trace(go.Scatter(x=monthly["signup_month"], y=monthly["avg_spend"],
                         mode="lines+markers", line=dict(color="#10b981", width=3),
                         name="Avg Spend"), row=2, col=1)
fig.update_layout(height=420, showlegend=False, margin=dict(t=40, b=40))
st.plotly_chart(fig, use_container_width=True)

st.subheader("Correlation Heatmap (Filtered Data)")
numeric = d.select_dtypes(include="number")
corr = numeric.corr(numeric_only=True)
fig = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.index,
                                colorscale="RdBu", zmid=0,
                                text=np.round(corr.values, 2), texttemplate="%{text}",
                                colorbar=dict(title="r")))
fig.update_layout(height=520, margin=dict(t=20, b=40))
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- data table --
st.divider()
st.subheader("📋 Filtered Data")
st.dataframe(d.head(100), use_container_width=True, height=400)
st.caption(f"Showing first 100 of {len(d):,} filtered rows.")

csv = d.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download filtered data (CSV)", data=csv,
                   file_name="neoverse_filtered.csv", mime="text/csv")
