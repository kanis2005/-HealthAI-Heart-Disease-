# app.py
import streamlit as st
import joblib
import pandas as pd

# Set the page title and icon
st.set_page_config(page_title="HealthAI: Heart Disease Predictor", page_icon="❤️")

# Title and description
st.title("❤️ HealthAI Suite - Heart Disease Risk Prediction")
st.markdown("""
This tool predicts the likelihood of heart disease based on patient health indicators.
Enter the patient's details below and click **Predict** to see the results.
""")

# Load the trained model
@st.cache_resource
def load_model():
    try:
        model = joblib.load("C:/Users/kanis/Videos/final project/heart_disease_rf_model.joblib")  # FIXED LINE
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None
    
model = load_model()

# Create input form in sidebar
st.sidebar.header("Patient Information")

# Input fields with helpful descriptions
age = st.sidebar.slider("Age", 20, 100, 50)
sex = st.sidebar.radio("Sex", ["Female", "Male"])
cp = st.sidebar.selectbox("Chest Pain Type", [
    "Typical angina", 
    "Atypical angina", 
    "Non-anginal pain", 
    "Asymptomatic"
])
trestbps = st.sidebar.slider("Resting Blood Pressure (mm Hg)", 90, 200, 120)
chol = st.sidebar.slider("Serum Cholesterol (mg/dl)", 100, 600, 200)
fbs = st.sidebar.radio("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
restecg = st.sidebar.selectbox("Resting ECG Results", [
    "Normal",
    "ST-T wave abnormality",
    "Left ventricular hypertrophy"
])
thalach = st.sidebar.slider("Max Heart Rate Achieved", 60, 220, 150)
exang = st.sidebar.radio("Exercise Induced Angina", ["No", "Yes"])
oldpeak = st.sidebar.slider("ST Depression induced by exercise", 0.0, 6.0, 1.0)
slope = st.sidebar.selectbox("Slope of Peak Exercise ST Segment", [
    "Upsloping",
    "Flat",
    "Downsloping"
])
ca = st.sidebar.slider("Number of Major Vessels Colored", 0, 3, 0)
thal = st.sidebar.selectbox("Thalassemia", [
    "Normal",
    "Fixed defect",
    "Reversible defect"
])

# Convert categorical inputs to numerical values
sex_num = 1 if sex == "Male" else 0
cp_num = ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"].index(cp)
fbs_num = 1 if fbs == "Yes" else 0
restecg_num = ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"].index(restecg)
exang_num = 1 if exang == "Yes" else 0
slope_num = ["Upsloping", "Flat", "Downsloping"].index(slope)
thal_num = ["Normal", "Fixed defect", "Reversible defect"].index(thal)

# Create feature array
features = [age, sex_num, cp_num, trestbps, chol, fbs_num, restecg_num, 
            thalach, exang_num, oldpeak, slope_num, ca, thal_num]

# Make prediction when button is clicked
if st.sidebar.button("Predict Heart Disease Risk"):
    if model is not None:
        try:
            # Create DataFrame with feature names
            feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                           'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
            input_df = pd.DataFrame([features], columns=feature_names)
            
            # Make prediction
            prediction = model.predict(input_df)
            prediction_proba = model.predict_proba(input_df)
            
            # Display results
            st.subheader("Prediction Results")
            
            if prediction[0] == 1:
                st.error(f"🚨 High Risk: Patient is likely to have heart disease")
                st.info(f"Confidence: {prediction_proba[0][1]*100:.2f}%")
            else:
                st.success(f"✅ Low Risk: Patient is unlikely to have heart disease")
                st.info(f"Confidence: {prediction_proba[0][0]*100:.2f}%")
            
            # Show probability breakdown
            st.subheader("Probability Breakdown")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Probability of No Disease", f"{prediction_proba[0][0]*100:.2f}%")
            with col2:
                st.metric("Probability of Disease", f"{prediction_proba[0][1]*100:.2f}%")
                
        except Exception as e:
            st.error(f"Error making prediction: {e}")
    else:
        st.error("Model not loaded properly. Please check the model file.")

# Add some information about the model in the main area
st.subheader("About This Model")
st.markdown("""
- **Algorithm**: Random Forest Classifier
- **Accuracy**: 98.5% on test data
- **Training Data**: 1,025 patient records
- **Features**: 13 clinical parameters

This model demonstrates the power of AI in healthcare diagnostics and risk assessment.
""")

# Footer
st.markdown("---")
st.caption("HealthAI Suite - Intelligent Analytics for Patient Care | GUVI Final Project")