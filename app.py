"""
HonestML - Streamlit Web App
ML Reliability Toolkit - Audit your models before deployment
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from honestml import audit_model

# Page configuration
st.set_page_config(
    page_title="HonestML Auditor",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
<style>
    .big-font {
        font-size: 20px !important;
        font-weight: bold;
    }
    .trust-score {
        font-size: 48px !important;
        font-weight: bold;
        text-align: center;
    }
    .verdict {
        font-size: 24px !important;
        font-weight: bold;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.title("🔍 HonestML Auditor")
st.markdown("*ML Reliability Toolkit - Audit your models before deployment*")
st.markdown("---")

# Sidebar info
with st.sidebar:
    st.markdown("## About")
    st.markdown("""
    **HonestML** helps you catch:
    - 🔴 Data leakage
    - 🟡 Overfitting
    - 🟡 Instability
    
    Before you deploy to production.
    """)
    st.markdown("---")
    st.markdown("### How it works")
    st.markdown("""
    1. Upload your CSV
    2. Select target column
    3. Click "Run Audit"
    4. Get Trust Score + Verdict
    """)
    st.markdown("---")
    st.markdown("### Trust Score")
    st.markdown("""
    - 🟢 **80-100**: Safe to deploy
    - 🟡 **60-79**: Deploy with monitoring
    - 🔴 **<60**: High risk, do not deploy
    """)

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    uploaded_file = st.file_uploader(
        "📁 Upload your CSV file",
        type=['csv'],
        help="Upload a CSV file with your data"
    )

with col2:
    st.markdown("### Sample Data")
    st.markdown("""
    Don't have data? Try the Titanic dataset:
    """)
    if st.button("📊 Load Titanic Sample"):
        from sklearn.datasets import fetch_openml
        titanic = fetch_openml(data_id=40945, as_frame=True).frame
        X = titanic[['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare']].copy()
        X['sex'] = (X['sex'] == 'male').astype(int)
        X = X.fillna(X.median())
        df_sample = X.copy()
        df_sample['survived'] = titanic['survived'].astype(int)
        st.session_state['sample_df'] = df_sample
        st.success("✅ Sample data loaded!")

# Data preview
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.session_state['df'] = df
    st.markdown("### 📊 Data Preview")
    st.dataframe(df.head(), use_container_width=True)
    st.caption(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")

elif 'sample_df' in st.session_state:
    df = st.session_state['sample_df']
    st.markdown("### 📊 Sample Data Preview (Titanic)")
    st.dataframe(df.head(), use_container_width=True)
    st.caption(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")

else:
    st.info("👈 Upload a CSV file or click 'Load Titanic Sample' to get started")
    st.stop()

# Target column selection
st.markdown("### 🎯 Select Target Column")

target_col = st.selectbox(
    "Choose the column you want to predict",
    options=df.columns.tolist(),
    help="This is the column your model will predict"
)

# Run audit button
st.markdown("---")

if st.button("🚀 Run HonestML Audit", type="primary"):
    with st.spinner("Running audit... This may take a moment..."):
        try:
            # Run the audit
            result = audit_model(df, target_col, verbose=False)
            
            # Display results
            st.markdown("## 📋 Audit Results")
            st.markdown("---")
            
            # Trust Score Display
            score = result['trust_score']
            verdict = result['verdict']
            
            # Color based on score
            if score >= 80:
                color = "green"
                emoji = "🟢"
            elif score >= 60:
                color = "orange"
                emoji = "🟡"
            else:
                color = "red"
                emoji = "🔴"
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"### Trust Score")
                st.markdown(f"<p class='trust-score' style='color:{color}'>{score}/100</p>", 
                           unsafe_allow_html=True)
                
                # Progress bar
                st.progress(score/100)
            
            with col2:
                st.markdown(f"### Verdict")
                st.markdown(f"<p class='verdict' style='color:{color}'>{emoji} {verdict}</p>", 
                           unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Model Performance
            st.markdown("### 📊 Model Performance")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Train AUC", f"{result['train_auc']:.4f}")
            with col2:
                st.metric("Test AUC", f"{result['test_auc']:.4f}")
            with col3:
                st.metric("Gap", f"{result['gap']:.4f}", 
                         delta="⚠️ Overfitting" if result['gap'] > 0.05 else "✅ Good")
            with col4:
                st.metric("CV Std", f"{result['cv_std']:.4f}",
                         delta="⚠️ Unstable" if result['cv_std'] > 0.03 else "✅ Stable")
            
            # Visual comparison chart
            fig = go.Figure(data=[
                go.Bar(name='Train', x=['AUC'], y=[result['train_auc']], marker_color='blue'),
                go.Bar(name='Test', x=['AUC'], y=[result['test_auc']], marker_color='green')
            ])
            fig.update_layout(title="Train vs Test AUC Comparison", height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Leak Detection
            st.markdown("### 🔍 Leak Detection")
            
            if result['leaks']:
                st.warning(f"⚠️ Potential leaks detected: {', '.join(result['leaks'])}")
            else:
                st.success("✅ No obvious leaks detected")
            
            st.markdown("---")
            
            # Penalties and Bonuses
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### ⚠️ Penalties Applied")
                if result['penalties']:
                    for p in result['penalties']:
                        st.error(p)
                else:
                    st.info("No penalties applied")
            
            with col2:
                st.markdown("### ✅ Bonuses Applied")
                if result['bonuses']:
                    for b in result['bonuses']:
                        st.success(b)
                else:
                    st.info("No bonuses applied")
            
            st.markdown("---")
            
            # Recommendation
            st.markdown("### 🎯 Recommendation")
            
            if score >= 80:
                st.success("""
                **✅ SAFE TO DEPLOY**
                
                The model shows good performance and stability.
                - Set up basic monitoring
                - Track performance weekly
                - Retrain monthly
                """)
            elif score >= 60:
                st.warning("""
                **⚠️ DEPLOY WITH MONITORING**
                
                The model has some issues to watch:
                - Monitor predictions for drift
                - Set up automated alerts
                - Plan for retraining in 2-4 weeks
                - Review leakage candidates
                """)
            else:
                st.error("""
                **🔴 HIGH RISK - DO NOT DEPLOY**
                
                Critical issues found:
                - Fix data leakage first
                - Collect more training data
                - Reduce overfitting
                - Improve stability
                - Retrain and re-audit
                """)
            
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
            st.info("Please check your data format and try again")

st.markdown("---")
st.caption("HonestML v1.0 | ML Reliability Toolkit")