import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# Page configuration
st.set_page_config(
    page_title="Patient Clustering Dashboard",
    page_icon="🏥",
    layout="wide"
)

# Title
st.title("🏥 Patient Clustering Analysis Dashboard")
st.markdown("---")

# Sidebar for upload
st.sidebar.header("📁 Upload Your Data")
uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    try:
        # Load data
        df = pd.read_csv(uploaded_file)
        
        st.sidebar.success("✅ File uploaded successfully!")
        
        # Dataset overview
        st.subheader("📊 Dataset Overview")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Patients", len(df))
        with col2:
            st.metric("Number of Features", len(df.columns))
        with col3:
            st.metric("Data Types", f"{len(df.select_dtypes(include=[np.number]).columns)} numerical")
        
        st.dataframe(df.head(), use_container_width=True)
        
        # Clustering parameters
        st.sidebar.header("⚙️ Clustering Settings")
        
        # Auto-detect numerical features
        numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
        
        features = st.sidebar.multiselect(
            "Select features for clustering:",
            options=numerical_features,
            default=numerical_features[:7] if len(numerical_features) >= 7 else numerical_features
        )
        
        n_clusters = st.sidebar.slider("Number of clusters:", 2, 10, 6)
        
        if st.sidebar.button("🚀 Run Clustering Analysis", type="primary"):
            with st.spinner("Performing clustering analysis..."):
                
                # Data preprocessing
                X = df[features].dropna()
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
                
                # K-means clustering
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                df['Cluster'] = kmeans.fit_predict(X_scaled)
                
                # Calculate silhouette score
                silhouette_avg = silhouette_score(X_scaled, df['Cluster'])
                
                # PCA for visualization
                pca = PCA(n_components=2)
                principal_components = pca.fit_transform(X_scaled)
                df['PC1'] = principal_components[:, 0]
                df['PC2'] = principal_components[:, 1]
                
                st.success(f"✅ Clustering completed! Silhouette Score: {silhouette_avg:.3f}")
                
                # Results section
                st.subheader("🎯 Clustering Results")
                
                # Cluster distribution and PCA visualization
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**📈 Cluster Distribution**")
                    cluster_counts = df['Cluster'].value_counts().sort_index()
                    fig, ax = plt.subplots(figsize=(10, 6))
                    bars = plt.bar(cluster_counts.index, cluster_counts.values, color='skyblue')
                    plt.xlabel('Cluster')
                    plt.ylabel('Number of Patients')
                    plt.title('Patient Distribution Across Clusters')
                    for i, count in enumerate(cluster_counts.values):
                        plt.text(i, count + 0.1, str(count), ha='center', va='bottom')
                    st.pyplot(fig)
                
                with col2:
                    st.write("**🔍 PCA Visualization**")
                    fig, ax = plt.subplots(figsize=(10, 6))
                    scatter = ax.scatter(df['PC1'], df['PC2'], c=df['Cluster'], cmap='viridis')
                    plt.xlabel('PC1')
                    plt.ylabel('PC2')
                    plt.title('Patient Clusters (PCA)')
                    plt.colorbar(scatter)
                    st.pyplot(fig)
                
                # Cluster profiles
                st.subheader("📋 Cluster Profiles")
                cluster_profile = df.groupby('Cluster')[features].mean().round(2)
                st.dataframe(cluster_profile, use_container_width=True)
                
                # Download section
                st.subheader("📥 Download Results")
                csv_full = df.to_csv(index=False)
                st.download_button(
                    label="📊 Download Full Clustered Data",
                    data=csv_full,
                    file_name='patient_clusters_full.csv',
                    mime='text/csv',
                    use_container_width=True
                )
                
    except Exception as e:
        st.error(f"Error processing file: {str(e)}")
        st.info("Please make sure your CSV file has the correct format.")

else:
    st.info("👈 Please upload a CSV file to get started!")