import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from operator import attrgetter

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Online Retail Sales Dashboard",
    page_icon="🛒",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e50a0 0%, #2d6bcf 100%);
        border-radius: 12px;
        padding: 20px;
        color: white;
        text-align: center;
    }
    .metric-label { font-size: 13px; opacity: 0.85; margin-bottom: 4px; }
    .metric-value { font-size: 28px; font-weight: 700; }
    .section-header {
        font-size: 20px;
        font-weight: 600;
        color: #1e50a0;
        border-left: 5px solid #1e50a0;
        padding-left: 10px;
        margin: 24px 0 12px 0;
    }
    .insight-box {
        background: #f0f5ff;
        border-left: 4px solid #2d6bcf;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 10px;
        font-size: 14px;
        color: #222;
    }
</style>
""", unsafe_allow_html=True)

# ── Data loading & caching ────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("online_retail.csv")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Totalprice"]  = df["Quantity"] * df["UnitPrice"]
    df = df.dropna(subset=["CustomerID", "Description"])
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    df = df[df["UnitPrice"] > 0]

    # Time features
    df["DayOfWeek"]    = df["InvoiceDate"].dt.day_name()
    df["Hour"]         = df["InvoiceDate"].dt.hour
    df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M")
    df["CohortMonth"]  = (
        df.groupby("CustomerID")["InvoiceDate"]
        .transform("min")
        .dt.to_period("M")
    )
    return df

df = load_data()

# ── Derived aggregates ────────────────────────────────────────────────────────
total_revenue    = df["Totalprice"].sum()
aov              = df.groupby("InvoiceNo")["Totalprice"].sum().mean()
n_transactions   = len(df)
n_customers      = int(df["CustomerID"].nunique())
n_products       = df["Description"].nunique()

monthly_sales    = df.groupby(pd.Grouper(key="InvoiceDate", freq="ME"))["Totalprice"].sum().reset_index()
country_sales    = df.groupby("Country")["Totalprice"].sum().sort_values(ascending=False).reset_index()
top_products_rev = df.groupby("Description")["Totalprice"].sum().sort_values(ascending=False)
top_products_qty = df.groupby("Description")["Quantity"].sum().sort_values(ascending=False)
day_order        = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
day_sales        = df.groupby("DayOfWeek")["Totalprice"].sum().reindex(day_order).reset_index()
hourly_sales     = df.groupby("Hour")["Totalprice"].sum().reset_index()

monthly_customers = (
    df.groupby("InvoiceMonth")["CustomerID"].nunique().reset_index()
)
monthly_customers.columns  = ["Month", "Customers"]
monthly_customers["Month"] = monthly_customers["Month"].astype(str)

# RFM
snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
rfm = df.groupby("CustomerID").agg(
    Recency=   ("InvoiceDate",  lambda x: (snapshot_date - x.max()).days),
    Frequency= ("InvoiceNo",    "nunique"),
    Monetary=  ("Totalprice",   "sum"),
).reset_index()
rfm["R_Score"] = pd.qcut(rfm["Recency"],   4, labels=False, duplicates="drop") + 1
rfm["F_Score"] = pd.qcut(rfm["Frequency"], 4, labels=False, duplicates="drop") + 1
rfm["M_Score"] = pd.qcut(rfm["Monetary"],  4, labels=False, duplicates="drop") + 1
rfm["RFM_Score"] = rfm[["R_Score","F_Score","M_Score"]].sum(axis=1)

def rfm_label(row):
    if row["RFM_Score"] >= 9:  return "Champion"
    elif row["RFM_Score"] >= 7: return "Loyal"
    elif row["RFM_Score"] >= 5: return "Potential"
    elif row["RFM_Score"] >= 3: return "At-Risk"
    else:                       return "Lost"

rfm["Segment"] = rfm.apply(rfm_label, axis=1)

# Retention cohort
cohorts = df.groupby(["CohortMonth","InvoiceMonth"])["CustomerID"].nunique().reset_index()
cohorts["CohortIndex"] = (cohorts["InvoiceMonth"] - cohorts["CohortMonth"]).apply(attrgetter("n"))
cohort_counts = cohorts.pivot(index="CohortMonth", columns="CohortIndex", values="CustomerID")
cohort_sizes  = cohort_counts.iloc[:, 0]
retention     = cohort_counts.divide(cohort_sizes, axis=0)
retention.index = retention.index.astype(str)

# Pareto
rfm_sorted = rfm.sort_values("Monetary", ascending=False).copy()
rfm_sorted["CumulativeRevenue"] = rfm_sorted["Monetary"].cumsum()
rfm_sorted["CumulativePerc"]    = rfm_sorted["CumulativeRevenue"] / rfm_sorted["Monetary"].sum() * 100

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 🛒 Online Retail Sales Dashboard")
st.markdown("**Presented by Syed Muhammad Ali** &nbsp;|&nbsp; Data: Dec 2010 – Dec 2011 &nbsp;|&nbsp; UK-based Gift & Home Decor Store")
st.divider()

# ── KPI Cards ─────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Total Revenue</div><div class="metric-value">£{total_revenue:,.0f}</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Avg Order Value</div><div class="metric-value">£{aov:,.0f}</div></div>', unsafe_allow_html=True)
with k3:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Transactions</div><div class="metric-value">{n_transactions:,}</div></div>', unsafe_allow_html=True)
with k4:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Unique Customers</div><div class="metric-value">{n_customers:,}</div></div>', unsafe_allow_html=True)
with k5:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Unique Products</div><div class="metric-value">{n_products:,}</div></div>', unsafe_allow_html=True)

st.markdown("")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 – Revenue Trends
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">1. Revenue Trends</div>', unsafe_allow_html=True)

col1, col2 = st.columns([3, 1])
with col1:
    fig = px.line(
        monthly_sales, x="InvoiceDate", y="Totalprice",
        title="Monthly Revenue Trend",
        labels={"InvoiceDate": "Month", "Totalprice": "Revenue (£)"},
        markers=True, color_discrete_sequence=["#1e50a0"],
    )
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("**Key Insights**")
    for txt in [
        "Sales were flat Jan–Aug 2011 (~£500k–700k/month).",
        "Revenue nearly doubled in Q4 due to holiday shopping.",
        "November 2011 was the peak month at ~£1.15 million.",
        "December drops sharply — data cut off mid-month.",
    ]:
        st.markdown(f'<div class="insight-box">{txt}</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 – Geographic Sales
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">2. Sales by Country</div>', unsafe_allow_html=True)

col1, col2 = st.columns([3, 1])
with col1:
    fig = px.bar(
        country_sales.head(10), x="Totalprice", y="Country",
        orientation="h", title="Top 10 Countries by Revenue",
        labels={"Totalprice": "Revenue (£)", "Country": ""},
        color="Totalprice", color_continuous_scale="Blues",
        text_auto=".3s",
    )
    fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("**Key Insights**")
    uk_pct = country_sales[country_sales["Country"] == "United Kingdom"]["Totalprice"].values[0] / total_revenue * 100
    for txt in [
        f"The UK accounts for **{uk_pct:.0f}%** of all revenue.",
        "Netherlands, Ireland, Germany & France are the only notable international markets.",
        "Huge international growth opportunity exists.",
    ]:
        st.markdown(f'<div class="insight-box">{txt}</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 – Product Performance
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">3. Product Performance</div>', unsafe_allow_html=True)

tab1, tab2 = st.tabs(["By Revenue", "By Quantity"])

with tab1:
    col1, col2 = st.columns([3, 1])
    with col1:
        data = top_products_rev.head(20).reset_index()
        data.columns = ["Product", "Revenue"]
        fig = px.bar(
            data, x="Revenue", y="Product", orientation="h",
            title="Top 20 Products by Revenue",
            color="Revenue", color_continuous_scale="Teal", text_auto=".3s",
        )
        fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"), height=550)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("**Key Insights**")
        for txt in [
            '"Paper Craft Little Birdie" is the #1 earner at £168,000.',
            '"Regency Cakestand 3 Tier" ranks 2nd at £142,000.',
            "Top 10 products account for a large share of all revenue.",
        ]:
            st.markdown(f'<div class="insight-box">{txt}</div>', unsafe_allow_html=True)

with tab2:
    col1, col2 = st.columns([3, 1])
    with col1:
        data = top_products_qty.head(20).reset_index()
        data.columns = ["Product", "Units Sold"]
        fig = px.bar(
            data, x="Units Sold", y="Product", orientation="h",
            title="Top 20 Products by Units Sold",
            color="Units Sold", color_continuous_scale="Oranges", text_auto=",",
        )
        fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"), height=550)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("**Key Insights**")
        for txt in [
            '"Paper Craft Little Birdie" also leads in units: 80,995 sold.',
            '"Medium Ceramic Top Storage Jar" is #2 at 77,916 units.',
            "High-volume items are not always the highest-revenue items.",
        ]:
            st.markdown(f'<div class="insight-box">{txt}</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 – Shopping Patterns
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">4. Shopping Patterns</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    fig = px.bar(
        day_sales, x="DayOfWeek", y="Totalprice",
        title="Revenue by Day of Week",
        labels={"DayOfWeek": "Day", "Totalprice": "Revenue (£)"},
        color="Totalprice", color_continuous_scale="Oranges", text_auto=".3s",
    )
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box">Thursday is the best day. Saturday has near-zero activity — the store effectively closes.</div>', unsafe_allow_html=True)

with col2:
    fig = px.line(
        hourly_sales, x="Hour", y="Totalprice",
        title="Hourly Sales Pattern",
        labels={"Hour": "Hour of Day", "Totalprice": "Revenue (£)"},
        markers=True, color_discrete_sequence=["#1e50a0"],
    )
    fig.update_layout(xaxis=dict(tickmode="linear", tick0=0, dtick=1))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box">Orders peak at 10am–12pm and drop off sharply after 4pm. Almost nothing before 6am or after 8pm — typical B2B wholesale buying pattern.</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 – Customer Analysis
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">5. Customer Analysis (RFM Segments)</div>', unsafe_allow_html=True)

seg_order  = ["Champion", "Loyal", "Potential", "At-Risk", "Lost"]
seg_colors = {"Champion": "#1a3f8f", "Loyal": "#2d6bcf", "Potential": "#5b9bd5",
              "At-Risk": "#f5a623", "Lost": "#d0021b"}
seg_counts = rfm["Segment"].value_counts().reindex(seg_order).reset_index()
seg_counts.columns = ["Segment", "Count"]

col1, col2 = st.columns([2, 1])
with col1:
    fig = px.bar(
        seg_counts, x="Segment", y="Count",
        title="Customer RFM Segment Distribution",
        labels={"Count": "Number of Customers"},
        color="Segment",
        color_discrete_map=seg_colors,
        text_auto=True,
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("**Segment Guide**")
    segment_info = {
        "Champion":  ("🏆", "#1a3f8f", "Buy often, recently, and spend the most. Top priority to retain."),
        "Loyal":     ("💙", "#2d6bcf", "Largest group. Consistent buyers. Core revenue base."),
        "Potential": ("🌱", "#5b9bd5", "Show promise. Targeted offers can lift them to Loyal."),
        "At-Risk":   ("⚠️", "#f5a623", "Were good customers, now quiet. Need win-back campaigns."),
        "Lost":      ("❌", "#d0021b", "Gone silent. Very unlikely to return."),
    }
    for seg, (icon, color, desc) in segment_info.items():
        cnt = seg_counts[seg_counts["Segment"] == seg]["Count"].values
        cnt_str = f"{int(cnt[0]):,}" if len(cnt) > 0 else "0"
        st.markdown(
            f'<div class="insight-box"><strong>{icon} {seg}</strong> ({cnt_str} customers)<br>{desc}</div>',
            unsafe_allow_html=True,
        )

# Revenue distribution per customer
col1, col2 = st.columns(2)
with col1:
    fig = px.histogram(
        rfm, x="Monetary", nbins=60,
        title="Revenue per Customer Distribution",
        labels={"Monetary": "Total Spending (£)", "count": "Number of Customers"},
        color_discrete_sequence=["#1e50a0"],
    )
    fig.update_layout(bargap=0.05)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box">Most customers spend under £2,000 total. A tiny group of heavy spenders drives most revenue.</div>', unsafe_allow_html=True)

with col2:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(1, len(rfm_sorted) + 1)),
        y=rfm_sorted["CumulativePerc"],
        mode="lines", name="Cumulative Revenue %",
        line=dict(color="#1e50a0", width=2),
    ))
    fig.add_hline(y=80, line_dash="dash", line_color="red", annotation_text="80% threshold")
    fig.update_layout(
        title="Pareto Analysis: Cumulative Revenue by Customers",
        xaxis_title="Customers (sorted by revenue)",
        yaxis_title="Cumulative Revenue %",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box">~25% of customers (~1,100 people) generate 80% of all revenue. Protecting this group is the highest-impact action.</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 – Retention & Customer Growth
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">6. Customer Retention & Growth</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    fig = px.line(
        monthly_customers, x="Month", y="Customers",
        title="Monthly Customer Count Trend",
        markers=True, color_discrete_sequence=["#2d6bcf"],
        labels={"Customers": "Number of Customers"},
    )
    fig.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="insight-box">Customer count grew steadily through 2011, peaking in November. The drop in December reflects incomplete data for that month.</div>', unsafe_allow_html=True)

with col2:
    ret_pct = (retention * 100).round(0)
    fig = px.imshow(
        ret_pct,
        title="Monthly Retention Rate (%)",
        labels=dict(x="Month After First Purchase", y="Cohort", color="Retention %"),
        color_continuous_scale="Blues",
        text_auto=".0f",
        aspect="auto",
    )
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)
    avg_m1 = retention.iloc[:, 1].mean() * 100
    st.markdown(f'<div class="insight-box">On average only <strong>{avg_m1:.0f}%</strong> of customers return the next month. Most stop buying after 2-3 months — retention is the biggest growth opportunity.</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 – Key Takeaways
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">7. Key Takeaways & Recommendations</div>', unsafe_allow_html=True)

takeaways = [
    ("🗓️ Holiday season is everything",  "Almost half the year's revenue is made in Oct–Nov. Plan stock, marketing, and staff heavily for this period."),
    ("🇬🇧 UK is the whole business",     f"The UK generates {uk_pct:.0f}% of revenue. International sales are tiny — a major untapped growth opportunity."),
    ("🎨 Paper Craft Birdie leads all",  "The #1 product in both units sold and revenue. Always keep it in stock and use it as a gateway product."),
    ("🔄 Most customers buy only once",  f"Only ~{avg_m1:.0f}% return next month. Loyalty programs, follow-up emails, and re-engagement offers are critical."),
    ("👑 80% revenue from 25% of buyers","Identify your top ~1,100 customers and give them VIP treatment — discounts, early access, personal outreach."),
]

for icon_title, desc in takeaways:
    st.markdown(
        f'<div class="insight-box"><strong>{icon_title}</strong><br>{desc}</div>',
        unsafe_allow_html=True,
    )

st.divider()
st.caption("Dashboard by Syed Muhammad Ali | Online Retail Dataset | March 2026")
