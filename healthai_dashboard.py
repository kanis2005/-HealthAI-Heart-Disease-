

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="HealthAI Suite - Hospital Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-card {
        background-color: #f0f8ff;
        padding: 2rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🏥 HealthAI Suite</h1>', unsafe_allow_html=True)
st.markdown("### Intelligent Hospital Length of Stay Prediction")

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/hospital.png", width=80)
    st.title("Navigation")
    
    app_mode = st.radio(
        "Choose Mode:",
        ["📊 Prediction", "📈 Analytics", "ℹ️ About"]
    )
    
    st.markdown("---")
    st.info("""
    **HealthAI Suite** provides AI-powered predictions 
    for hospital length of stay to optimize resource 
    planning and patient care.
    """)

# Main content based on selection
if app_mode == "📊 Prediction":
    st.header("Patient Length of Stay Prediction")
    
    # Input form
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("Hospital Information")
            hospital_code = st.slider("Hospital Code", 1, 50, 15)
            available_rooms = st.slider("Available Extra Rooms", 0, 10, 2)
            hospital_city = st.slider("Hospital City Code", 1, 10, 5)
            
        with col2:
            st.subheader("Patient Details")
            visitors = st.slider("Visitors with Patient", 0, 10, 3)
            deposit = st.slider("Admission Deposit ($)", 1000, 20000, 6000, step=500)
            bed_grade = st.select_slider("Bed Grade", options=[1, 2, 3, 4, 5], value=2)
            
        with col3:
            st.subheader("Location")
            patient_city = st.slider("Patient City Code", 1, 10, 8)
            st.info("""
            **Feature Importance:**
            - Admission Deposit: 38%
            - Visitors: 32.5%
            - Hospital Capacity: 8.3%
            """)
        
        submitted = st.form_submit_button("🚀 Predict Length of Stay", use_container_width=True)

    if submitted:
        # Prepare data for API
        patient_data = {
            "Hospital_code": hospital_code,
            "Available_Extra_Rooms_in_Hospital": available_rooms,
            "Visitors_with_Patient": visitors,
            "Admission_Deposit": float(deposit),
            "Bed_Grade": bed_grade,
            "City_Code_Hospital": hospital_city,
            "City_Code_Patient": patient_city
        }
        
        # Call your API
        try:
            with st.spinner("🤖 AI is predicting..."):
                response = requests.post("http://localhost:8000/predict", json=patient_data)
                
            if response.status_code == 200:
                result = response.json()
                
                # Display results
                st.markdown("---")
                st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Predicted Stay", f"{result['prediction']} days")
                
                with col2:
                    st.metric("Confidence", f"{result['confidence']*100:.1f}%")
                
                with col3:
                    st.metric("Status", "Successful")
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Visualization
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number+delta",
                    value = result['prediction'],
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Length of Stay (days)"},
                    gauge = {
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 20], 'color': "lightgreen"},
                            {'range': [20, 50], 'color': "yellow"},
                            {'range': [50, 100], 'color': "red"}
                        ]
                    }
                ))
                
                st.plotly_chart(fig, use_container_width=True)
                
            else:
                st.error("❌ Prediction failed. Please try again.")
                
        except requests.exceptions.ConnectionError:
            st.warning("""
            ⚠️ **API Server Not Running**
            
            Please start your FastAPI server first:
            ```bash
            python api.py
            ```
            Or run the API cells in your deployment notebook.
            """)

elif app_mode == "📈 Analytics":
    st.header("Hospital Analytics Dashboard")
    
    # Sample analytics data
    st.subheader("Feature Importance Analysis")
    
    importance_data = {
        'Feature': ['Admission Deposit', 'Visitors with Patient', 'Available Extra Rooms', 
                   'City Code Patient', 'Hospital Code', 'Bed Grade', 'City Code Hospital'],
        'Importance': [38.0, 32.5, 8.3, 7.6, 6.3, 3.8, 3.5]
    }
    
    df_importance = pd.DataFrame(importance_data)
    
    fig = px.bar(df_importance, x='Importance', y='Feature', orientation='h',
                 title='Feature Importance for Length of Stay Prediction')
    st.plotly_chart(fig, use_container_width=True)
    
    # Sample statistics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Average Stay", "37.2 days")
    with col2:
        st.metric("Prediction Accuracy", "75.4%")
    with col3:
        st.metric("Model R² Score", "0.245")

elif app_mode == "ℹ️ About":
    st.header("About HealthAI Suite")
    
    st.info("""
    **HealthAI Suite** is an intelligent healthcare analytics platform that uses machine learning 
    to predict hospital length of stay, helping healthcare providers optimize resource allocation 
    and improve patient care outcomes.
    """)
    
    st.subheader("📊 Model Performance")
    st.write("""
    - **Mean Absolute Error (MAE)**: 13.37 days
    - **Root Mean Squared Error (RMSE)**: 18.04 days  
    - **R² Score**: 0.245
    - **Key Features**: Admission Deposit, Visitor Count, Hospital Capacity
    """)
    
    st.subheader("🚀 Technology Stack")
    st.write("""
    - **Backend**: FastAPI, Python
    - **Machine Learning**: Scikit-learn, Random Forest
    - **Frontend**: Streamlit
    - **Data**: Hospital patient records
    """)

# Footer
st.markdown("---")
st.caption("© 2024 HealthAI Suite - Intelligent Healthcare Analytics")