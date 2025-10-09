import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Page configuration
st.set_page_config(
    page_title="Patient Readmission Predictor",
    page_icon="🏥",
    layout="wide"
)

# Title
st.title("🏥 Patient Readmission Prediction Dashboard")
st.markdown("Predict which patients are at risk of readmission within 30 days")

# Generate sample data function
def generate_sample_data():
    """Generate realistic patient data with readmission labels"""
    np.random.seed(42)
    n_patients = 1000
    
    data = {
        'Patient_ID': range(1, n_patients + 1),
        'Age': np.random.normal(55, 15, n_patients).astype(int),
        'Length_of_Stay': np.random.poisson(12, n_patients),
        'Admission_Deposit': np.random.normal(7000, 3000, n_patients).astype(int),
        'Visitors_Per_Week': np.random.poisson(4, n_patients),
        'Number_of_Procedures': np.random.poisson(3, n_patients),
        'Emergency_Admission': np.random.choice([0, 1], n_patients, p=[0.7, 0.3]),
        'Previous_Admissions': np.random.poisson(2, n_patients),
        'Chronic_Conditions': np.random.poisson(2, n_patients),
        'Medication_Count': np.random.poisson(3, n_patients),
    }
    
    df = pd.DataFrame(data)
    
    # Ensure realistic ranges
    df['Age'] = df['Age'].clip(18, 95)
    df['Length_of_Stay'] = df['Length_of_Stay'].clip(1, 30)
    df['Admission_Deposit'] = df['Admission_Deposit'].clip(1000, 20000)
    df['Visitors_Per_Week'] = df['Visitors_Per_Week'].clip(0, 10)
    df['Number_of_Procedures'] = df['Number_of_Procedures'].clip(1, 8)
    df['Previous_Admissions'] = df['Previous_Admissions'].clip(0, 8)
    df['Chronic_Conditions'] = df['Chronic_Conditions'].clip(0, 6)
    df['Medication_Count'] = df['Medication_Count'].clip(1, 8)
    
    # Create realistic readmission target
    readmission_risk = (
        df['Age'] / 80 +
        df['Length_of_Stay'] / 30 +
        df['Chronic_Conditions'] / 6 +
        df['Number_of_Procedures'] / 8 +
        np.random.normal(0, 0.2, n_patients)
    )
    
    df['Readmitted_30days'] = (readmission_risk > readmission_risk.quantile(0.7)).astype(int)
    
    return df

# Load or generate data
df = generate_sample_data()

# Sidebar
st.sidebar.header("⚙️ Settings")
st.sidebar.info("This app predicts patient readmission risk using machine learning")

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🤖 Model Training", "🔮 Predict", "📈 Analytics"])

with tab1:
    st.header("📊 Data Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Patients", len(df))
    with col2:
        st.metric("Readmission Rate", f"{df['Readmitted_30days'].mean():.2%}")
    with col3:
        st.metric("Average Age", f"{df['Age'].mean():.1f} years")
    with col4:
        st.metric("Average Stay", f"{df['Length_of_Stay'].mean():.1f} days")
    
    st.subheader("Sample Data")
    st.dataframe(df.head(10), use_container_width=True)
    
    # Data distribution
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Readmission Distribution")
        fig, ax = plt.subplots(figsize=(8, 6))
        df['Readmitted_30days'].value_counts().plot(kind='bar', ax=ax, color=['skyblue', 'salmon'])
        ax.set_title('Readmission Distribution (0=No, 1=Yes)')
        ax.set_xlabel('Readmitted within 30 days')
        ax.set_ylabel('Number of Patients')
        st.pyplot(fig)
    
    with col2:
        st.subheader("Age Distribution by Readmission")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.boxplot(data=df, x='Readmitted_30days', y='Age', ax=ax)
        ax.set_title('Age Distribution by Readmission Status')
        st.pyplot(fig)

with tab2:
    st.header("🤖 Machine Learning Model")
    
    # Feature selection
    features = st.multiselect(
        "Select features for prediction:",
        options=['Age', 'Length_of_Stay', 'Admission_Deposit', 'Visitors_Per_Week', 
                'Number_of_Procedures', 'Emergency_Admission', 'Previous_Admissions', 
                'Chronic_Conditions', 'Medication_Count'],
        default=['Age', 'Length_of_Stay', 'Chronic_Conditions', 'Number_of_Procedures', 'Previous_Admissions']
    )
    
    if len(features) < 2:
        st.warning("Please select at least 2 features")
    else:
        # Prepare data
        X = df[features]
        y = df['Readmitted_30days']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model
        if st.button("🚀 Train Model"):
            with st.spinner("Training Random Forest model..."):
                model = RandomForestClassifier(n_estimators=100, random_state=42)
                model.fit(X_train_scaled, y_train)
                
                # Predictions
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                
                # Metrics
                accuracy = accuracy_score(y_test, y_pred)
                
                st.success(f"✅ Model trained successfully!")
                
                # Display results
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Accuracy", f"{accuracy:.2%}")
                with col2:
                    st.metric("Test Patients", len(X_test))
                with col3:
                    st.metric("Readmissions in Test", f"{y_test.mean():.2%}")
                
                # Feature importance
                st.subheader("🔍 Feature Importance")
                feature_importance = pd.DataFrame({
                    'feature': features,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=True)
                
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.barh(feature_importance['feature'], feature_importance['importance'])
                ax.set_xlabel('Importance')
                ax.set_title('Feature Importance for Readmission Prediction')
                st.pyplot(fig)
                
                # Confusion matrix
                st.subheader("📋 Confusion Matrix")
                cm = confusion_matrix(y_test, y_pred)
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                ax.set_xlabel('Predicted')
                ax.set_ylabel('Actual')
                ax.set_title('Confusion Matrix')
                st.pyplot(fig)
                
                # Store model in session state
                st.session_state.model = model
                st.session_state.scaler = scaler
                st.session_state.features = features

with tab3:
    st.header("🔮 Predict Readmission Risk")
    
    if 'model' not in st.session_state:
        st.warning("⚠️ Please train the model first in the 'Model Training' tab")
    else:
        st.info("Enter patient details to predict readmission risk")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.number_input("Age", min_value=18, max_value=95, value=55)
            length_of_stay = st.number_input("Length of Stay (days)", min_value=1, max_value=30, value=10)
            admission_deposit = st.number_input("Admission Deposit ($)", min_value=1000, max_value=20000, value=7000)
        
        with col2:
            visitors_per_week = st.number_input("Visitors Per Week", min_value=0, max_value=10, value=4)
            procedures = st.number_input("Number of Procedures", min_value=1, max_value=8, value=3)
            emergency_admission = st.selectbox("Emergency Admission", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        
        with col3:
            previous_admissions = st.number_input("Previous Admissions", min_value=0, max_value=8, value=2)
            chronic_conditions = st.number_input("Chronic Conditions", min_value=0, max_value=6, value=2)
            medication_count = st.number_input("Medication Count", min_value=1, max_value=8, value=3)
        
        if st.button("🎯 Predict Readmission Risk", type="primary"):
            # Create input array
            input_data = np.array([[age, length_of_stay, admission_deposit, visitors_per_week, 
                                  procedures, emergency_admission, previous_admissions, 
                                  chronic_conditions, medication_count]])
            
            # Keep only selected features
            input_df = pd.DataFrame(input_data, columns=['Age', 'Length_of_Stay', 'Admission_Deposit', 'Visitors_Per_Week', 
                                                        'Number_of_Procedures', 'Emergency_Admission', 'Previous_Admissions', 
                                                        'Chronic_Conditions', 'Medication_Count'])
            input_data_selected = input_df[st.session_state.features].values
            
            # Scale input
            input_scaled = st.session_state.scaler.transform(input_data_selected)
            
            # Predict
            prediction = st.session_state.model.predict(input_scaled)[0]
            probability = st.session_state.model.predict_proba(input_scaled)[0][1]
            
            # Display results
            st.markdown("---")
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == 1:
                    st.error(f"🚨 HIGH RISK OF READMISSION")
                else:
                    st.success(f"✅ LOW RISK OF READMISSION")
                
                st.metric("Probability", f"{probability:.2%}")
            
            with col2:
                st.subheader("Recommended Actions:")
                if prediction == 1:
                    st.write("""
                    - **Close monitoring** after discharge
                    - **Follow-up appointments** within 7 days
                    - **Patient education** on medication adherence
                    - **Home health care** referral
                    - **24/7 support line** access
                    """)
                else:
                    st.write("""
                    - **Standard discharge** protocol
                    - **Routine follow-up** in 30 days
                    - **Medication management** education
                    - **Lifestyle recommendations**
                    """)

with tab4:
    st.header("📈 Analytics & Insights")
    
    # High-risk patient profile
    high_risk = df[df['Readmitted_30days'] == 1]
    low_risk = df[df['Readmitted_30days'] == 0]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 High-Risk Patient Profile")
        st.write(f"**Average Age:** {high_risk['Age'].mean():.1f} years")
        st.write(f"**Average Stay:** {high_risk['Length_of_Stay'].mean():.1f} days")
        st.write(f"**Chronic Conditions:** {high_risk['Chronic_Conditions'].mean():.1f}")
        st.write(f"**Procedures:** {high_risk['Number_of_Procedures'].mean():.1f}")
        st.write(f"**Previous Admissions:** {high_risk['Previous_Admissions'].mean():.1f}")
    
    with col2:
        st.subheader("📈 Risk Factors Comparison")
        comparison_data = pd.DataFrame({
            'High Risk': high_risk[['Age', 'Length_of_Stay', 'Chronic_Conditions', 'Number_of_Procedures']].mean(),
            'Low Risk': low_risk[['Age', 'Length_of_Stay', 'Chronic_Conditions', 'Number_of_Procedures']].mean()
        })
        st.dataframe(comparison_data.round(2))
    
    # Risk factors visualization
    st.subheader("📋 Key Risk Factors")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Age distribution
    axes[0,0].hist([low_risk['Age'], high_risk['Age']], bins=15, alpha=0.7, label=['Low Risk', 'High Risk'])
    axes[0,0].set_xlabel('Age')
    axes[0,0].set_ylabel('Number of Patients')
    axes[0,0].set_title('Age Distribution by Risk')
    axes[0,0].legend()
    
    # Length of stay
    axes[0,1].hist([low_risk['Length_of_Stay'], high_risk['Length_of_Stay']], bins=15, alpha=0.7, label=['Low Risk', 'High Risk'])
    axes[0,1].set_xlabel('Length of Stay (days)')
    axes[0,1].set_ylabel('Number of Patients')
    axes[0,1].set_title('Length of Stay by Risk')
    axes[0,1].legend()
    
    # Chronic conditions
    chronic_conditions_comparison = pd.DataFrame({
        'Low Risk': low_risk['Chronic_Conditions'].value_counts().sort_index(),
        'High Risk': high_risk['Chronic_Conditions'].value_counts().sort_index()
    }).fillna(0)
    chronic_conditions_comparison.plot(kind='bar', ax=axes[1,0])
    axes[1,0].set_xlabel('Number of Chronic Conditions')
    axes[1,0].set_ylabel('Number of Patients')
    axes[1,0].set_title('Chronic Conditions by Risk')
    
    # Procedures
    procedures_comparison = pd.DataFrame({
        'Low Risk': low_risk['Number_of_Procedures'].value_counts().sort_index(),
        'High Risk': high_risk['Number_of_Procedures'].value_counts().sort_index()
    }).fillna(0)
    procedures_comparison.plot(kind='bar', ax=axes[1,1])
    axes[1,1].set_xlabel('Number of Procedures')
    axes[1,1].set_ylabel('Number of Patients')
    axes[1,1].set_title('Procedures by Risk')
    
    plt.tight_layout()
    st.pyplot(fig)

# Footer
st.markdown("---")
st.markdown("🏥 **Patient Readmission Prediction System** | Using Machine Learning to Improve Healthcare Outcomes")

print("✅ Readmission prediction app is ready!")