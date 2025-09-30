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
    initial_sidebar_state="expanded"
)

# ---------- Custom CSS for Enhanced UI ----------
st.markdown("""
<style>
    /* Main background styling */
    .main {
        background-color: #f8f9fa;
    }
    
    /* Header styling */
    .header-style {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Card styling for metrics */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        border-left: 4px solid #667eea;
        margin-bottom: 1rem;
    }
    
    /* Risk level badges */
    .risk-high {
        background-color: #ff4757;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        text-align: center;
    }
    
    .risk-medium {
        background-color: #ffa502;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        text-align: center;
    }
    
    .risk-low {
        background-color: #2ed573;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        text-align: center;
    }
    
    /* Recommendation cards */
    .recommendation-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
    }
    
    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Custom select box styling */
    .stSelectbox > div > div {
        background-color: white;
        border-radius: 8px;
    }
    
    /* Chart container styling */
    .chart-container {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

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
        recs.append("Immediate one-on-one with manager to understand constraints and provide support.")
        recs.append("Implement a short-term improvement plan (2 weeks) with measurable bay-hour targets.")
        recs.append("Consider role-fit assessment or cross-account movement if no improvement is observed.")
    elif risk == "Medium":
        recs.append("Schedule a manager check-in to align expectations (15-20 minutes).")
        recs.append("Offer flexible support such as mentoring or adjusted start times, with one-week monitoring.")
        recs.append("Provide time-management guidance and reminders about bay-hour policies.")
    else:
        recs.append("No action needed,maintain as a positive example and acknowledge good performance.")
        recs.append("Continue regular monthly monitoring of attendance metrics.")
        recs.append("Encourage peer mentoring for consistently low-risk employees.")
    
    if not np.isnan(ao) and ao < office_threshold:
        recs.append(f"🎯 **Office Hours Focus**: Current {ao:.2f}h < required {office_threshold}h — investigate barriers")
    if not np.isnan(ab) and ab < bay_threshold:
        recs.append(f"🎯 **Bay Hours Focus**: Current {ab:.2f}h < required {bay_threshold}h — check allocation issues")
    
    return recs

def draw_employee_charts(df_all, row):
    metrics = ["Avg. Office hrs", "Avg. Bay hrs"]
    medians = df_all[metrics].median().to_frame(name="company_median").reset_index().rename(columns={"index":"metric"})
    emp_vals = pd.DataFrame({
        "metric": metrics,
        "employee": [row.get(m, np.nan) for m in metrics],
    })
    comp = pd.merge(emp_vals, medians, on="metric", how="left")
    
    # Custom colors for the bar chart
    colors = ['#667eea', '#764ba2']
    
    fig_bar = px.bar(comp.melt(id_vars="metric"), x="value", y="metric", color="variable",
                     barmode="group", orientation="h",
                     labels={"value":"Hours", "metric":"Metric"},
                     color_discrete_sequence=colors)
    fig_bar.update_layout(
        height=380,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#2c3e50"),
        title="Employee vs Company Average Hours"
    )
    
    fig_hist = px.histogram(df_all, x="Avg. Office hrs", nbins=20, marginal="box",
                            labels={"Avg. Office hrs":"Avg Office hrs (hours)"},
                            color_discrete_sequence=['#667eea'])
    emp_val = row.get("Avg. Office hrs", None)
    if emp_val is not None and not np.isnan(emp_val):
        fig_hist.add_vline(x=emp_val, line_dash="dash", line_color="red",
                           annotation_text=f"Employee: {emp_val:.2f}h")
    fig_hist.update_layout(
        height=380,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#2c3e50"),
        title="Distribution of Office Hours Across Company"
    )
    return fig_bar, fig_hist

def get_risk_badge(risk_level):
    """Return HTML for risk level badge"""
    if risk_level == "High":
        return f'<div class="risk-high">{risk_level} Risk</div>'
    elif risk_level == "Medium":
        return f'<div class="risk-medium">{risk_level} Risk</div>'
    else:
        return f'<div class="risk-low">{risk_level} Risk</div>'

# ---------- Main App ----------

# Header with gradient
st.markdown("""
<div class="header-style">
    <h1 style="margin:0; padding:0;">🕒 Attendance Analytics Dashboard</h1>
    <p style="margin:0; padding:0; opacity:0.9;">Next Best Action Recommender • Employee Performance Insights</p>
</div>
""", unsafe_allow_html=True)

# 🔹 Set your Excel file path here:
file_path = r"C:\Users\Abdullakhan.patan\OneDrive - Mu Sigma Business Solutions Pvt. Ltd\Desktop\AProjects\Final project\attendance.xlsx"

# Load dataset
try:
    df = pd.read_excel(file_path)
    df.columns = df.columns.str.strip()  # clean column names
    df["Fake ID"] = df["Fake ID"].astype(str).str.strip()

    # Convert 24-hour format times to numeric hours
    df["Avg. Office hrs"] = df["Avg. Office hrs"].apply(time_to_hours)
    df["Avg. Bay hrs"] = df["Avg. Bay hrs"].apply(time_to_hours)

    # Convert rest numeric columns
    df = parse_numeric_columns(df)
    
except Exception as e:
    st.error(f"Error loading data: {str(e)}")
    st.stop()

# Sidebar with enhanced styling
st.sidebar.markdown("""
<div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1rem; border-radius: 10px; color: white; margin-bottom: 2rem;">
    <h3 style="margin:0; text-align: center;">⚙️ Settings</h3>
</div>
""", unsafe_allow_html=True)

# Thresholds in sidebar
st.sidebar.header("Performance Thresholds")
office_threshold = st.sidebar.slider("🏢 Minimum Office hrs", 6.0, 12.0, 9.0, step=0.25, 
                                    help="Set the minimum expected office hours per day")
bay_threshold = st.sidebar.slider("💻 Minimum Bay hrs", 4.0, 9.0, 7.0, step=0.25,
                                 help="Set the minimum expected bay hours per day")

# Compute risk
df_scored = compute_risk_scores(df, office_threshold=office_threshold, bay_threshold=bay_threshold)

# Risk distribution in sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("📊 Risk Distribution")
risk_counts = df_scored["risk_level"].value_counts()
for level, count in risk_counts.items():
    st.sidebar.write(f"{level}: {count} employees")

# Main content area
col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("### 👤 Employee Selection")
    
    # Employee selection with search
    id_list = df_scored["Fake ID"].tolist()
    selected = st.selectbox("Choose Employee ID", options=id_list, key="employee_selector")
    
    # Quick stats card
    emp_row = employee_summary_row(df_scored, selected)
    if emp_row is not None:
        st.markdown("### 📈 Quick Stats")
        st.markdown(f"""
        <div class="metric-card">
            <h4 style="margin:0 0 1rem 0; color: #667eea;">Performance Metrics</h4>
            <p><strong>Office Hours:</strong> {emp_row['Avg. Office hrs']:.2f}h</p>
            <p><strong>Bay Hours:</strong> {emp_row['Avg. Bay hrs']:.2f}h</p>
            <p><strong>Full-Day Leave:</strong> {emp_row.get('Full-Day leave', 0)}</p>
        </div>
        """, unsafe_allow_html=True)

with col2:
    if emp_row is not None:
        # Risk level with badge
        st.markdown("### 🎯 Risk Assessment")
        risk_badge = get_risk_badge(emp_row["risk_level"])
        st.markdown(risk_badge, unsafe_allow_html=True)
        
        # Performance metrics in columns
        st.markdown("### 📊 Performance Overview")
        m1, m2, m4 = st.columns(3)
        
        with m1:
            office_hrs = emp_row['Avg. Office hrs']
            status = "✅" if office_hrs >= office_threshold else "⚠️"
            st.metric("Office Hours", f"{office_hrs:.2f}h", 
                     delta=f"{status} Target: {office_threshold}h", 
                     delta_color="normal" if office_hrs >= office_threshold else "off")
        
        with m2:
            bay_hrs = emp_row['Avg. Bay hrs']
            status = "✅" if bay_hrs >= bay_threshold else "⚠️"
            st.metric("Bay Hours", f"{bay_hrs:.2f}h", 
                     delta=f"{status} Target: {bay_threshold}h",
                     delta_color="normal" if bay_hrs >= bay_threshold else "off")
        
        with m4:
            full_day_leave = emp_row.get('Full-Day leave', 0)
            st.metric("Full-Day Leaves", f"{full_day_leave}")

# Charts section
st.markdown("---")
st.markdown("### 📈 Comparative Analysis")

chart1, chart2 = st.columns(2)

with chart1:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    fig_bar, fig_hist = draw_employee_charts(df_scored, emp_row)
    st.plotly_chart(fig_bar, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with chart2:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.plotly_chart(fig_hist, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# Recommendations section
st.markdown("---")
st.markdown("### 🎯 Recommended Actions")

recommendations = make_recommendations(emp_row, office_threshold, bay_threshold)

for i, recommendation in enumerate(recommendations):
    st.markdown(f"""
    <div class="recommendation-card">
        <h4 style="margin:0; color:white;">Step {i+1}</h4>
        <p style="margin:0; color:white; opacity:0.9;">{recommendation}</p>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p>Attendance Analytics Dashboard • Built with Streamlit</p>
</div>
""", unsafe_allow_html=True)