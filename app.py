
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.ensemble import IsolationForest

# --- UI Setup ---
st.set_page_config(page_title="PhilGEPS Fraud Radar", layout="wide")
st.title("🚨 LGU Procurement Anomaly Detector")
st.markdown("Upload raw PhilGEPS data to engineer features and flag statistically improbable local contracts.")

# --- Sidebar Controls ---
st.sidebar.header("Audit Parameters")
budget_cap = st.sidebar.number_input("Filter Big Infrastructure (Max PHP):", value=100000000)
contamination_level = st.sidebar.slider("Skepticism Level (Contamination %):", min_value=0.01, max_value=1.0, value=0.1, step=0.01) / 100

# --- The Data Refinery (Cached so it only runs once!) ---
@st.cache_data(show_spinner=False)
def load_and_engineer_data(file):
    # 1. Load Data
    if file.name.endswith('.parquet'):
        df = pd.read_parquet(file)
    else:
        df = pd.read_csv(file)
        
    # 2. Clean Data (Time travelers & nulls)
    df = df.dropna(subset=['award_date', 'contract_amount', 'awardee_name', 'organization_name'])
    # Convert dates safely
    df['award_date'] = pd.to_datetime(df['award_date'], errors='coerce')
    df = df[df['award_date'].dt.year <= 2026]
    
    df['awardee_name'] = df['awardee_name'].astype(str).str.upper().str.strip()
    df['organization_name'] = df['organization_name'].astype(str).str.upper().str.strip()
    
    # 3. Engineer Suki (Monopoly) Features
    suki_counts = df.groupby(['organization_name', 'awardee_name']).size().reset_index(name='agency_supplier_win_count')
    df = df.merge(suki_counts, on=['organization_name', 'awardee_name'], how='left')
    
    agency_total = df.groupby('organization_name').size().reset_index(name='agency_total_contracts')
    df = df.merge(agency_total, on='organization_name', how='left')
    df['supplier_dominance_ratio'] = df['agency_supplier_win_count'] / df['agency_total_contracts']
    
    # 4. Engineer Smurfing Features
    df['distance_to_1M_threshold'] = np.where(
        df['contract_amount'] <= 1000000,
        1000000 - df['contract_amount'],
        99999999 
    )
    
    return df

# --- File Uploader ---
uploaded_file = st.file_uploader("Upload PhilGEPS Parquet/CSV File", type=['parquet', 'csv'])

if uploaded_file is not None:
    with st.spinner("Refining 5.4 Million Rows... (This will take a moment on the first upload)"):
        # This calls our cached function above
        master_df = load_and_engineer_data(uploaded_file)
            
    with st.spinner(f"Filtering local contracts under {budget_cap:,.0f} PHP..."):
        df_filtered = master_df[master_df['contract_amount'] <= budget_cap].copy()
        features = df_filtered[['contract_amount', 'agency_supplier_win_count', 'supplier_dominance_ratio', 'distance_to_1M_threshold']].dropna()

    with st.spinner("Training Isolation Forest and hunting anomalies..."):
        model = IsolationForest(n_estimators=100, contamination=contamination_level, random_state=42, n_jobs=-1)
        df_filtered.loc[features.index, 'anomaly_score'] = model.fit_predict(features)
        
        # Extract Cartels
        cartels = df_filtered[df_filtered['anomaly_score'] == -1]
        display_columns = ['organization_name', 'awardee_name', 'contract_amount', 'award_date', 'agency_supplier_win_count', 'supplier_dominance_ratio']

    # --- Display Results ---
    # --- Executive Summary Metrics ---
    st.markdown("### 📊 Executive Summary")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(label="Total Local Contracts Analyzed", value=f"{len(df_filtered):,}")
    with col2:
        st.metric(label="High-Risk Anomalies Flagged", value=f"{len(cartels):,}", delta="Action Required", delta_color="inverse")
    with col3:
        max_anomaly = cartels['contract_amount'].max() if not cartels.empty else 0
        st.metric(label="Highest Flagged Contract", value=f"₱{max_anomaly:,.2f}")

    # --- Clean Cartel Database ---
    st.markdown("### 🚨 Flagged Cartels Database")
    st.dataframe(
        cartels.sort_values(by='contract_amount', ascending=False)[display_columns],
        use_container_width=True,
        hide_index=True  # Clean UI upgrade!
    )

    # --- Interactive Visual Forensics (SHAP) ---
    st.markdown("### 🔍 AI Visual Forensics")
    st.markdown("Select a flagged supplier to generate their algorithmic receipt.")

    # Dropdown menu populated only with the flagged bad actors
    selected_company = st.selectbox("Target Supplier:", cartels['awardee_name'].unique())

    if selected_company:
        with st.spinner(f"Extracting receipts for {selected_company}..."):
            # Grab the exact math for the selected company
            target_row = cartels[cartels['awardee_name'] == selected_company].iloc[0:1]
            target_features = target_row[['contract_amount', 'agency_supplier_win_count', 'supplier_dominance_ratio', 'distance_to_1M_threshold']]

            # Calculate SHAP values
            explainer = shap.TreeExplainer(model)
            shap_values = explainer(target_features)

            # Render the Waterfall chart inside Streamlit
            fig, ax = plt.subplots(figsize=(10, 5))
            # show=False prevents SHAP from freezing the app with a pop-up window
            shap.plots.waterfall(shap_values[0], show=False) 
            
            # Display it on the dashboard
            st.pyplot(fig)
            
            # Clear the memory buffer so it doesn't overlap on the next click
            plt.clf()
