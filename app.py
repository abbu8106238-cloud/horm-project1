# app.py
"""
Attendance Next-Best-Action Recommender - Streamlit app
Author: ChatGPT (updated for 24-hour time)
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="Attendance — Next Best Action Recommender",
    page_icon="🕒",
    layout="wide",
)

# ---------- Utilities ----------
def time_to_hours(val):
    """Convert HH:MM or HH:MM:SS string to float hours"""
    try:
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float)):
            return float(val)
        parts = str(val).split(":")
        if len(parts) == 2:
            h, m = parts
            return float(h) + float(m)/60
        elif len(parts) == 3:
            h, m, s = parts
            return float(h) + float(m)/60 + float(s)/3600
        else:
            return float(val)
    except:
        return np.nan

def parse_numeric_columns(df):
    numeric_cols = [
        "Avg. Office hrs", "Avg. Bay hrs", "Avg. Break hrs", "Avg. Cafeteria hrs",
        "Avg. OOO hrs", "Unbilled", "Half-Day leave", "Full-Day leave",
        "Online Check-in", "Excemptions", "Unallocated"
    ]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "").str.strip(), errors="coerce")
    return df

def compute_risk_scores(df, office_threshold=9.0, bay_threshold=7.0):
    df2 = df.copy()
    eps = 1e-6
    std_off = max(df2["Avg. Office hrs"].std(skipna=True), eps)
    std_bay = max(df2["Avg. Bay hrs"].std(skipna=True), eps)
    med_unb = df2["Unbilled"].median(skipna=True)
    std_unb = max(df2["Unbilled"].std(skipna=True), eps)
    med_full = df2["Full-Day leave"].median(skipna=True)
    std_full = max(df2["Full-Day leave"].std(skipna=True), eps)
    scores = []
    for _, row in df2.iterrows():
        ao = row.get("Avg. Office hrs", np.nan)
        ab = row.get("Avg. Bay hrs", np.nan)
        unb = row.get("Unbilled", np.nan)
        fd = row.get("Full-Day leave", np.nan)
        z_off = max(0.0, (office_threshold - (ao if not np.isnan(ao) else office_threshold)) / std_off)
        z_bay = max(0.0, (bay_threshold - (ab if not np.isnan(ab) else bay_threshold)) / std_bay)
        z_unb = max(0.0, ((unb - med_unb) / std_unb) if not np.isnan(unb) else 0.0)
        z_full = max(0.0, ((fd - med_full) / std_full) if not np.isnan(fd) else 0.0)
        score = z_off * 2.0 + z_bay * 3.0 + z_unb * 1.0 + z_full * 1.0
        scores.append(score)
    df2["risk_score"] = scores
    df2["risk_pctile"] = df2["risk_score"].rank(pct=True)
    def classify(p):
        if p >= 0.75:
            return "High"
        elif p >= 0.40:
            return "Medium"
        else:
            return "Low"
    df2["risk_level"] = df2["risk_pctile"].apply(classify)
    return df2

def employee_summary_row(df, emp_id):
    mask = df["Fake ID"] == str(emp_id)
    if mask.sum() == 0:
        return None
    return df[mask].iloc[0]

def make_recommendations(row, office_threshold=9.0, bay_threshold=7.0):
    recs = []
    risk = row.get("risk_level", "Low")
    ao = row.get("Avg. Office hrs", np.nan)
    ab = row.get("Avg. Bay hrs", np.nan)
    if risk == "High":
        recs.append("1) Immediate 1:1 with manager to understand constraints & offer support.")
        recs.append("2) Short-term Improvement Plan (2 weeks) with measurable bay-hour targets.")
        recs.append("3) If not improved, consider role-fit assessment or cross-account movement.")
    elif risk == "Medium":
        recs.append("1) Manager check-in + align expectations (15-20 min).")
        recs.append("2) Offer flexible start-time or mentoring; set 1-week monitoring.")
        recs.append("3) Provide quick time-management tips and remind bay-hour policy.")
    else:
        recs.append("1) No action needed — keep as positive example; send appreciation note.")
        recs.append("2) Monitor monthly; consider spot recognition for good attendance.")
        recs.append("3) Encourage to mentor peers if consistently low risk.")
    if not np.isnan(ao) and ao < office_threshold:
        recs.append(f"Targeted: Avg. Office hrs = {ao:.2f} < required {office_threshold}h — ask about barriers.")
    if not np.isnan(ab) and ab < bay_threshold:
        recs.append(f"Targeted: Avg. Bay hrs = {ab:.2f} < required {bay_threshold}h — check allocation issues.")
    return recs

def draw_employee_charts(df_all, row):
    metrics = ["Avg. Office hrs", "Avg. Bay hrs", "Avg. Break hrs"]
    medians = df_all[metrics].median().to_frame(name="company_median").reset_index().rename(columns={"index":"metric"})
    emp_vals = pd.DataFrame({
        "metric": metrics,
        "employee": [row.get(m, np.nan) for m in metrics],
    })
    comp = pd.merge(emp_vals, medians, on="metric", how="left")
    fig_bar = px.bar(comp.melt(id_vars="metric"), x="value", y="metric", color="variable",
                     barmode="group", orientation="h",
                     labels={"value":"Hours", "metric":"Metric"})
    fig_bar.update_layout(height=380)
    fig_hist = px.histogram(df_all, x="Avg. Office hrs", nbins=20, marginal="box",
                            labels={"Avg. Office hrs":"Avg Office hrs (hours)"})
    emp_val = row.get("Avg. Office hrs", None)
    if emp_val is not None and not np.isnan(emp_val):
        fig_hist.add_vline(x=emp_val, line_dash="dash", line_color="red",
                           annotation_text=f"Employee: {emp_val:.2f}h")
    fig_hist.update_layout(height=380)
    return fig_bar, fig_hist

# ---------- Main App ----------
st.title("🕒 Attendance → Next Best Action Recommender")

# 🔹 Set your Excel file path here:
file_path = r"C:\Users\Abdullakhan.patan\OneDrive - Mu Sigma Business Solutions Pvt. Ltd\Desktop\AProjects\Final project\attendance.xlsx"

# Load dataset
df = pd.read_excel(file_path)
df.columns = df.columns.str.strip()  # clean column names
df["Fake ID"] = df["Fake ID"].astype(str).str.strip()

# Convert 24-hour format times to numeric hours
df["Avg. Office hrs"] = df["Avg. Office hrs"].apply(time_to_hours)
df["Avg. Bay hrs"] = df["Avg. Bay hrs"].apply(time_to_hours)

# Convert rest numeric columns
df = parse_numeric_columns(df)

# Thresholds
st.sidebar.header("Thresholds")
office_threshold = st.sidebar.slider("Minimum Office hrs", 6.0, 12.0, 9.0, step=0.25)
bay_threshold = st.sidebar.slider("Minimum Bay hrs", 4.0, 9.0, 7.0, step=0.25)

# Compute risk
df_scored = compute_risk_scores(df, office_threshold=office_threshold, bay_threshold=bay_threshold)

# Select employee
st.subheader("Select Employee")
id_list = df_scored["Fake ID"].tolist()
selected = st.selectbox("Choose Fake ID", options=id_list)

emp_row = employee_summary_row(df_scored, selected)
if emp_row is None:
    st.error(f"No record found for Fake ID = {selected}")
    st.stop()

# Summary
c1, c2, c3 = st.columns(3)
c1.metric("Avg. Office hrs", f"{emp_row['Avg. Office hrs']:.2f}")
c2.metric("Avg. Bay hrs", f"{emp_row['Avg. Bay hrs']:.2f}")
c3.metric("Risk Level", emp_row["risk_level"])

# Graphs
fig_bar, fig_hist = draw_employee_charts(df_scored, emp_row)
g1, g2 = st.columns(2)
g1.plotly_chart(fig_bar, use_container_width=True)
g2.plotly_chart(fig_hist, use_container_width=True)

# Recommendations
st.subheader("Recommended Actions")
for r in make_recommendations(emp_row, office_threshold, bay_threshold):
    st.write("• " + r)
