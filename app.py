import streamlit as st
import pandas as pd
import joblib
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from io import BytesIO

# Page Configuration
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={'About': "Professional Customer Segmentation Dashboard"}
)

# Custom CSS for styling
st.markdown("""
<style>
    .main {
        padding: 2rem;
    }
    .sidebar .sidebar-content {
        
        padding: 2rem 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
    }
    .stTabs [data-baseweb="tab-list"] button {
        font-size: 1rem;
        font-weight: 600;
    }
    h1 {
        color: #667eea;
        border-bottom: 3px solid #667eea;
        padding-bottom: 0.5rem;
    }
    h2 {
        color: #764ba2;
    }
    .divider {
        border-top: 2px solid #667eea;
        margin: 1.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Load Models
@st.cache_resource
def load_models():
    scaler = joblib.load("model_file/scaler.pkl")
    pca = joblib.load("model_file/pca.pkl")
    kmeans = joblib.load("model_file/kmeans.pkl")
    return scaler, pca, kmeans

scaler, pca, kmeans = load_models()

with open("model_file/features.json") as f:
    features = json.load(f)

# ===================== SIDEBAR FILTERS =====================
st.sidebar.markdown("## 🎛️ Control Panel")

with st.sidebar:
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    # File Upload
    st.markdown("### 📁 Data Upload")
    file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"], key="file_upload")
    
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    if file:
        st.markdown("### 🔧 Processing Options")
        
        # Number of clusters slider
        n_clusters = st.slider(
            "Number of Clusters (for visualization)",
            min_value=2,
            max_value=10,
            value=4,
            help="Adjust clusters for elbow curve analysis"
        )
        
        st.markdown("#### Data Filters")
        filter_enable = st.checkbox("Enable Advanced Filters", value=False)
        
        filters = {}
        if filter_enable:
            # Income filter
            if "Income" in features:
                income_range = st.slider(
                    "Income Range",
                    min_value=0,
                    max_value=300000,
                    value=(0, 300000),
                    step=10000
                )
                filters["Income"] = income_range
            
            # Age filter (calculated from Year_Birth)
            if "Year_Birth" in features:
                age_range = st.slider(
                    "Age Range (calculated)",
                    min_value=18,
                    max_value=100,
                    value=(25, 75),
                    step=1
                )
                filters["Age"] = age_range
            
            # Total Spend filter
            st.write("**Spending Category Filters**")
            min_spend = st.number_input(
                "Minimum Total Spend",
                min_value=0,
                value=0,
                step=100
            )
            filters["MinSpend"] = min_spend
        
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        
        st.markdown("### 📊 Analysis Options")
        show_elbow = st.checkbox("Show Elbow Curve", value=True)
        show_pca = st.checkbox("Show PCA Visualization", value=True)
        show_dist = st.checkbox("Show Cluster Distribution", value=True)

# ===================== MAIN CONTENT =====================
st.markdown("# 📊 Customer Segmentation Dashboard")
st.markdown("*Professional tool for customer clustering and analysis*")

if file:
    # Load data
    df = pd.read_csv(file) if file.name.endswith(".csv") else pd.read_excel(file)
    
    st.markdown("### 📋 Data Preview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", len(df))
    with col2:
        st.metric("Total Features", len(df.columns))
    with col3:
        st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    with st.expander("📍 View Raw Data", expanded=False):
        st.dataframe(df.head(10), use_container_width=True)
    
    # Feature Engineering
    def feature_engineering(df):
        df = df.copy()
        
        # Calculate derived features
        df["TotalSpend"] = (
            df["MntWines"] + df["MntFruits"] + df["MntMeatProducts"] +
            df["MntFishProducts"] + df["MntSweetProducts"] + df["MntGoldProds"]
        )
        df["TotalPurchases"] = (
            df["NumWebPurchases"] + df["NumCatalogPurchases"] + df["NumStorePurchases"]
        )
        df["Age"] = 2024 - df["Year_Birth"]
        
        # Handle categorical encoding for Education
        if "Education" in df.columns:
            education_dummies = pd.get_dummies(df["Education"], prefix="Education", drop_first=False)
            for col in education_dummies.columns:
                df[col] = education_dummies[col].astype(int)
        else:
            # Create default education columns if not present
            for edu in ["Education_Basic", "Education_Graduation", "Education_Master", "Education_PhD"]:
                if edu not in df.columns:
                    df[edu] = 0
        
        # Handle categorical encoding for Marital Status
        if "Marital_Status" in df.columns:
            marital_dummies = pd.get_dummies(df["Marital_Status"], prefix="Marital_Status", drop_first=False)
            for col in marital_dummies.columns:
                df[col] = marital_dummies[col].astype(int)
        else:
            # Create default marital status columns if not present
            for status in ["Marital_Status_Alone", "Marital_Status_Divorced", "Marital_Status_Married", 
                          "Marital_Status_Single", "Marital_Status_Together", "Marital_Status_Widow", "Marital_Status_YOLO"]:
                if status not in df.columns:
                    df[status] = 0
        
        return df
    
    df = feature_engineering(df)
    
    # Apply Filters
    filtered_df = df.copy()
    if filter_enable and filters:
        if "Income" in filters:
            income_range = filters["Income"]
            filtered_df = filtered_df[
                (filtered_df["Income"] >= income_range[0]) & 
                (filtered_df["Income"] <= income_range[1])
            ]
        
        if "Age" in filters:
            age_range = filters["Age"]
            filtered_df = filtered_df[
                (filtered_df["Age"] >= age_range[0]) & 
                (filtered_df["Age"] <= age_range[1])
            ]
        
        if "MinSpend" in filters:
            filtered_df = filtered_df[filtered_df["TotalSpend"] >= filters["MinSpend"]]
        
        st.info(f"📌 Filtered Records: {len(filtered_df)} / {len(df)}")
    
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    # Predict Clusters
    if st.button("🚀 Run Clustering Analysis", key="predict_btn", use_container_width=True):
        with st.spinner("Processing data..."):
            try:
                X = filtered_df[features].copy()
            except KeyError as e:
                # Handle missing features
                missing_cols = [col for col in features if col not in filtered_df.columns]
                st.warning(f"⚠️ Creating missing features: {missing_cols}")
                
                X = filtered_df.copy()
                for col in features:
                    if col not in X.columns:
                        X[col] = 0
                X = X[features]
            
            try:
                # Handle missing values
                for col in features:
                    if col in X.columns:
                        X[col] = X[col].fillna(X[col].median() if X[col].dtype != 'object' else 0)
                
                X_scaled = scaler.transform(X)
                X_pca = pca.transform(X_scaled)
                labels = kmeans.predict(X_pca)
                
                filtered_df["Cluster"] = labels
                
                # Store in session state
                st.session_state.clustered_df = filtered_df.copy()
                st.session_state.X_pca = X_pca
                st.session_state.n_clusters = n_clusters
                
                st.success("✅ Clustering completed successfully!")
                
            except Exception as e:
                st.error(f"❌ Error during clustering: {str(e)}")
                st.info("Please check your data format and ensure it matches the expected structure.")
    
    # Display Results
    if "clustered_df" in st.session_state:
        clustered_df = st.session_state.clustered_df
        X_pca = st.session_state.X_pca
        
        st.markdown("### 📈 Clustering Results")
        
        # Tabs for different views
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🎯 K-Means Analysis", "📉 Distributions", "💾 Export"])
        
        with tab1:
            col1, col2, col3, col4 = st.columns(4)
            
            cluster_counts = clustered_df["Cluster"].value_counts().sort_index()
            with col1:
                st.metric("Total Clusters", len(cluster_counts))
            with col2:
                st.metric("Largest Cluster", cluster_counts.max())
            with col3:
                st.metric("Smallest Cluster", cluster_counts.min())
            with col4:
                st.metric("Records Analyzed", len(clustered_df))
            
            # Cluster Distribution Bar Chart
            st.markdown("#### Cluster Distribution")
            fig, ax = plt.subplots(figsize=(10, 5))
            colors = plt.cm.Set3(np.linspace(0, 1, len(cluster_counts)))
            ax.bar(cluster_counts.index, cluster_counts.values, color=colors, edgecolor='black', linewidth=1.5)
            ax.set_xlabel("Cluster", fontsize=12, fontweight='bold')
            ax.set_ylabel("Count", fontsize=12, fontweight='bold')
            ax.set_title("Customer Distribution Across Clusters", fontsize=14, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
        
        with tab2:
            st.markdown("#### K-Means Clustering Visualization")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Elbow Curve
                if show_elbow:
                    st.markdown("**Elbow Curve Analysis**")
                    inertias = []
                    silhouette_scores = []
                    K_range = range(1, st.session_state.n_clusters + 1)
                    
                    with st.spinner("Computing elbow curve..."):
                        for k in K_range:
                            km = KMeans(n_clusters=k, random_state=42, n_init=10)
                            km.fit(X_pca)
                            inertias.append(km.inertia_)
                    
                    fig, ax = plt.subplots(figsize=(8, 5))
                    ax.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
                    ax.set_xlabel("Number of Clusters (k)", fontsize=11, fontweight='bold')
                    ax.set_ylabel("Inertia", fontsize=11, fontweight='bold')
                    ax.set_title("Elbow Method for Optimal K", fontsize=12, fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig)
            
            with col2:
                # PCA Scatter Plot
                if show_pca:
                    st.markdown("**PCA 2D Projection**")
                    fig, ax = plt.subplots(figsize=(8, 5))
                    scatter = ax.scatter(
                        X_pca[:, 0], 
                        X_pca[:, 1], 
                        c=clustered_df["Cluster"], 
                        cmap='Set3', 
                        s=50, 
                        alpha=0.7,
                        edgecolors='black',
                        linewidth=0.5
                    )
                    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})", fontsize=11, fontweight='bold')
                    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})", fontsize=11, fontweight='bold')
                    ax.set_title("Customer Clusters in PCA Space", fontsize=12, fontweight='bold')
                    cbar = plt.colorbar(scatter, ax=ax)
                    cbar.set_label("Cluster", fontsize=10, fontweight='bold')
                    plt.tight_layout()
                    st.pyplot(fig)
        
        with tab3:
            if show_dist:
                st.markdown("#### Feature Distribution by Cluster")
                
                # Select features for comparison
                numeric_cols = ["Income", "Age", "TotalSpend", "TotalPurchases"]
                available_cols = [col for col in numeric_cols if col in clustered_df.columns]
                
                selected_feature = st.selectbox(
                    "Select feature to analyze",
                    available_cols
                )
                
                if selected_feature:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    for cluster in sorted(clustered_df["Cluster"].unique()):
                        data = clustered_df[clustered_df["Cluster"] == cluster][selected_feature]
                        ax.hist(data, alpha=0.6, label=f"Cluster {cluster}", bins=20)
                    
                    ax.set_xlabel(selected_feature, fontsize=11, fontweight='bold')
                    ax.set_ylabel("Frequency", fontsize=11, fontweight='bold')
                    ax.set_title(f"{selected_feature} Distribution by Cluster", fontsize=12, fontweight='bold')
                    ax.legend()
                    ax.grid(axis='y', alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig)
                
                # Cluster Statistics
                st.markdown("#### Cluster Statistics")
                cluster_stats = clustered_df.groupby("Cluster")[available_cols].agg(['mean', 'std']).round(2)
                st.dataframe(cluster_stats, use_container_width=True)
        
        with tab4:
            st.markdown("#### Export Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # CSV Export
                csv = clustered_df.to_csv(index=False).encode()
                st.download_button(
                    label="📥 Download as CSV",
                    data=csv,
                    file_name="customer_clusters.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            with col2:
                # Excel Export
                excel_buffer = BytesIO()
                clustered_df.to_excel(excel_buffer, index=False, engine='openpyxl')
                excel_buffer.seek(0)
                
                st.download_button(
                    label="📊 Download as Excel",
                    data=excel_buffer.getvalue(),
                    file_name="customer_clusters.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )
            
            st.markdown("#### Preview Clustered Data")
            st.dataframe(clustered_df.head(20), use_container_width=True)

else:
    st.info("👆 Upload a CSV or Excel file to get started!")
