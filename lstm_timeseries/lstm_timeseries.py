import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import MinMaxScaler
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Patient Vital Monitoring",
    page_icon="📈",
    layout="wide"
)

# Title
st.title("📈 Patient Vital Sign Monitoring with LSTM")
st.markdown("Predict patient deterioration using Long Short-Term Memory networks")

def generate_synthetic_vital_data():
    """Generate realistic patient vital sign time series data"""
    np.random.seed(42)
    
    # Generate 24 hours of data (1440 minutes)
    time_points = 1440
    timestamps = [datetime.now() - timedelta(minutes=time_points-i) for i in range(time_points)]
    
    # Base vital signs for a stable patient
    base_heart_rate = 72
    base_blood_pressure_sys = 120
    base_blood_pressure_dia = 80
    base_oxygen_sat = 98
    base_resp_rate = 16
    base_temperature = 37.0
    
    data = []
    
    for i in range(time_points):
        # Add realistic variations and trends
        time_factor = i / time_points
        
        # Simulate gradual deterioration in some patients
        if i > 1000:  # Last few hours show deterioration
            deterioration = (i - 1000) / 400
        else:
            deterioration = 0
        
        # Heart rate with realistic variability
        heart_rate = base_heart_rate + np.random.normal(0, 3) + deterioration * 15
        
        # Blood pressure trends
        bp_sys = base_blood_pressure_sys + np.random.normal(0, 5) + deterioration * 20
        bp_dia = base_blood_pressure_dia + np.random.normal(0, 3) + deterioration * 10
        
        # Oxygen saturation (decreases with deterioration)
        oxygen_sat = base_oxygen_sat + np.random.normal(0, 0.5) - deterioration * 4
        
        # Respiratory rate (increases with deterioration)
        resp_rate = base_resp_rate + np.random.normal(0, 1) + deterioration * 8
        
        # Temperature (slight fever with deterioration)
        temperature = base_temperature + np.random.normal(0, 0.1) + deterioration * 1.2
        
        # Risk score based on vital signs
        risk_score = (
            max(0, heart_rate - 100) / 40 +
            max(0, bp_sys - 140) / 60 +
            max(0, 95 - oxygen_sat) / 10 +
            max(0, resp_rate - 22) / 15 +
            max(0, temperature - 38) / 2
        )
        
        data.append({
            'timestamp': timestamps[i],
            'heart_rate': max(40, min(180, heart_rate)),
            'blood_pressure_sys': max(70, min(200, bp_sys)),
            'blood_pressure_dia': max(40, min(120, bp_dia)),
            'oxygen_saturation': max(85, min(100, oxygen_sat)),
            'respiratory_rate': max(8, min(40, resp_rate)),
            'temperature': max(36.0, min(40.0, temperature)),
            'risk_score': max(0, min(10, risk_score)),
            'deterioration_alert': 1 if risk_score > 3 else 0
        })
    
    return pd.DataFrame(data)

def create_lstm_model(sequence_length, n_features):
    """Create LSTM model for time series prediction"""
    model = keras.Sequential([
        # First LSTM layer
        layers.LSTM(100, return_sequences=True, input_shape=(sequence_length, n_features)),
        layers.Dropout(0.2),
        
        # Second LSTM layer
        layers.LSTM(100, return_sequences=True),
        layers.Dropout(0.2),
        
        # Third LSTM layer
        layers.LSTM(50, return_sequences=False),
        layers.Dropout(0.2),
        
        # Dense layers
        layers.Dense(50, activation='relu'),
        layers.Dense(25, activation='relu'),
        layers.Dense(1, activation='sigmoid')  # Risk prediction
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    
    return model

def prepare_sequences(data, sequence_length=60):
    """Prepare sequences for LSTM training"""
    features = ['heart_rate', 'blood_pressure_sys', 'oxygen_saturation', 'respiratory_rate', 'temperature']
    target = 'deterioration_alert'
    
    # Scale features
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data[features])
    
    X, y = [], []
    
    for i in range(sequence_length, len(data)):
        X.append(scaled_data[i-sequence_length:i])
        y.append(data[target].iloc[i])
    
    return np.array(X), np.array(y), scaler

def main():
    # Generate sample data
    df = generate_synthetic_vital_data()
    
    # Sidebar
    st.sidebar.header("⚙️ LSTM Parameters")
    
    sequence_length = st.sidebar.slider("Sequence Length (minutes)", 30, 120, 60)
    lstm_units = st.sidebar.slider("LSTM Units", 50, 200, 100)
    epochs = st.sidebar.slider("Training Epochs", 10, 100, 50)
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Vital Signs", "🤖 LSTM Training", "🔮 Predictions", "🏥 Clinical View"])
    
    with tab1:
        st.header("📊 Patient Vital Signs Dashboard")
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            current_hr = df['heart_rate'].iloc[-1]
            st.metric("Heart Rate", f"{current_hr:.0f} bpm", 
                     delta="High" if current_hr > 100 else "Normal" if current_hr > 60 else "Low")
        with col2:
            current_o2 = df['oxygen_saturation'].iloc[-1]
            st.metric("O₂ Saturation", f"{current_o2:.1f}%", 
                     delta="Critical" if current_o2 < 92 else "Low" if current_o2 < 95 else "Normal")
        with col3:
            current_rr = df['respiratory_rate'].iloc[-1]
            st.metric("Respiratory Rate", f"{current_rr:.0f} /min", 
                     delta="High" if current_rr > 22 else "Normal")
        with col4:
            current_risk = df['risk_score'].iloc[-1]
            risk_color = "red" if current_risk > 3 else "orange" if current_risk > 1.5 else "green"
            st.metric("Risk Score", f"{current_risk:.1f}", delta_color="off")
        
        # Vital signs visualization
        st.subheader("Vital Signs Over Time")
        
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Heart Rate', 'Blood Pressure', 'Oxygen Saturation', 
                          'Respiratory Rate', 'Temperature', 'Risk Score'),
            vertical_spacing=0.08
        )
        
        # Heart Rate
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['heart_rate'], name='Heart Rate',
                      line=dict(color='red'), showlegend=False),
            row=1, col=1
        )
        fig.add_hline(y=100, line_dash="dash", line_color="red", row=1, col=1)
        fig.add_hline(y=60, line_dash="dash", line_color="green", row=1, col=1)
        
        # Blood Pressure
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['blood_pressure_sys'], name='Systolic BP',
                      line=dict(color='blue'), showlegend=False),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['blood_pressure_dia'], name='Diastolic BP',
                      line=dict(color='lightblue'), showlegend=False),
            row=1, col=2
        )
        
        # Oxygen Saturation
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['oxygen_saturation'], name='O₂ Sat',
                      line=dict(color='green'), showlegend=False),
            row=2, col=1
        )
        fig.add_hline(y=95, line_dash="dash", line_color="orange", row=2, col=1)
        fig.add_hline(y=92, line_dash="dash", line_color="red", row=2, col=1)
        
        # Respiratory Rate
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['respiratory_rate'], name='Resp Rate',
                      line=dict(color='purple'), showlegend=False),
            row=2, col=2
        )
        fig.add_hline(y=22, line_dash="dash", line_color="red", row=2, col=2)
        
        # Temperature
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['temperature'], name='Temperature',
                      line=dict(color='orange'), showlegend=False),
            row=3, col=1
        )
        fig.add_hline(y=38, line_dash="dash", line_color="red", row=3, col=1)
        
        # Risk Score
        fig.add_trace(
            go.Scatter(x=df['timestamp'], y=df['risk_score'], name='Risk Score',
                      line=dict(color='red'), showlegend=False),
            row=3, col=2
        )
        fig.add_hline(y=3, line_dash="dash", line_color="red", row=3, col=2)
        fig.add_hline(y=1.5, line_dash="dash", line_color="orange", row=3, col=2)
        
        fig.update_layout(height=800, title_text="Patient Vital Signs Monitoring")
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.header("🤖 LSTM Model Training")
        
        if st.button("🚀 Train LSTM Model", type="primary"):
            with st.spinner("Training LSTM model on vital sign data..."):
                # Prepare data
                X, y, scaler = prepare_sequences(df, sequence_length)
                
                # Split data
                split_idx = int(0.8 * len(X))
                X_train, X_test = X[:split_idx], X[split_idx:]
                y_train, y_test = y[:split_idx], y[split_idx:]
                
                # Create and train model
                model = create_lstm_model(sequence_length, X.shape[2])
                
                # Train model
                history = model.fit(
                    X_train, y_train,
                    batch_size=32,
                    epochs=epochs,
                    validation_data=(X_test, y_test),
                    verbose=0
                )
                
                st.success("✅ LSTM model trained successfully!")
                
                # Display training results
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Training History")
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
                    
                    # Loss
                    ax1.plot(history.history['loss'], label='Training Loss')
                    ax1.plot(history.history['val_loss'], label='Validation Loss')
                    ax1.set_title('Model Loss')
                    ax1.set_xlabel('Epoch')
                    ax1.set_ylabel('Loss')
                    ax1.legend()
                    
                    # Accuracy
                    ax2.plot(history.history['accuracy'], label='Training Accuracy')
                    ax2.plot(history.history['val_accuracy'], label='Validation Accuracy')
                    ax2.set_title('Model Accuracy')
                    ax2.set_xlabel('Epoch')
                    ax2.set_ylabel('Accuracy')
                    ax2.legend()
                    
                    st.pyplot(fig)
                
                with col2:
                    st.subheader("Model Performance")
                    
                    # Evaluate model
                    train_loss, train_acc, train_prec, train_rec = model.evaluate(X_train, y_train, verbose=0)
                    test_loss, test_acc, test_prec, test_rec = model.evaluate(X_test, y_test, verbose=0)
                    
                    metrics_df = pd.DataFrame({
                        'Metric': ['Accuracy', 'Precision', 'Recall'],
                        'Training': [train_acc, train_prec, train_rec],
                        'Testing': [test_acc, test_prec, test_rec]
                    })
                    
                    st.dataframe(metrics_df.round(3), use_container_width=True)
                    
                    # Store model in session state
                    st.session_state.model = model
                    st.session_state.scaler = scaler
                    st.session_state.sequence_length = sequence_length
    
    with tab3:
        st.header("🔮 Real-time Predictions")
        
        if 'model' not in st.session_state:
            st.warning("⚠️ Please train the LSTM model first in the 'LSTM Training' tab")
        else:
            st.subheader("Patient Deterioration Risk Prediction")
            
            # Use recent data for prediction
            recent_data = df.tail(st.session_state.sequence_length)
            features = ['heart_rate', 'blood_pressure_sys', 'oxygen_saturation', 'respiratory_rate', 'temperature']
            
            # Scale and prepare sequence
            scaled_sequence = st.session_state.scaler.transform(recent_data[features])
            prediction_sequence = scaled_sequence.reshape(1, st.session_state.sequence_length, len(features))
            
            # Make prediction
            risk_prediction = st.session_state.model.predict(prediction_sequence, verbose=0)[0][0]
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("LSTM Risk Prediction", f"{risk_prediction:.3f}")
                
                if risk_prediction > 0.7:
                    st.error("🚨 HIGH RISK - Immediate intervention needed")
                elif risk_prediction > 0.3:
                    st.warning("⚠️ MODERATE RISK - Close monitoring required")
                else:
                    st.success("✅ LOW RISK - Stable condition")
            
            with col2:
                st.metric("Clinical Risk Score", f"{recent_data['risk_score'].iloc[-1]:.2f}")
                
            with col3:
                # Trend analysis
                risk_trend = "Increasing" if risk_prediction > 0.5 else "Stable" if risk_prediction > 0.2 else "Decreasing"
                st.metric("Risk Trend", risk_trend)
            
            # Feature importance (simulated)
            st.subheader("Risk Factor Analysis")
            feature_importance = {
                'Heart Rate': abs(recent_data['heart_rate'].iloc[-1] - 72) / 40,
                'Oxygen Saturation': max(0, 95 - recent_data['oxygen_saturation'].iloc[-1]) / 10,
                'Respiratory Rate': max(0, recent_data['respiratory_rate'].iloc[-1] - 16) / 15,
                'Blood Pressure': abs(recent_data['blood_pressure_sys'].iloc[-1] - 120) / 40,
                'Temperature': max(0, recent_data['temperature'].iloc[-1] - 37.5) / 2
            }
            
            importance_df = pd.DataFrame({
                'Feature': list(feature_importance.keys()),
                'Contribution': list(feature_importance.values())
            }).sort_values('Contribution', ascending=True)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(importance_df['Feature'], importance_df['Contribution'])
            ax.set_xlabel('Risk Contribution')
            ax.set_title('Contributing Factors to Deterioration Risk')
            st.pyplot(fig)
    
    with tab4:
        st.header("🏥 Clinical Decision Support")
        
        st.subheader("Early Warning System")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info("""
            **LSTM Model Capabilities:**
            - Pattern recognition in time series data
            - Early detection of deterioration trends
            - Multivariate analysis of vital signs
            - Real-time risk scoring
            - Predictive alerts before critical events
            """)
        
        with col2:
            st.info("""
            **Clinical Applications:**
            - ICU patient monitoring
            - Post-operative care
            - Sepsis early detection
            - Cardiac event prediction
            - Respiratory failure anticipation
            """)
        
        st.subheader("Intervention Guidelines")
        
        intervention_data = {
            'Risk Level': ['Low (0-0.3)', 'Moderate (0.3-0.7)', 'High (0.7-1.0)'],
            'Monitoring Frequency': ['Every 4 hours', 'Every 1 hour', 'Continuous'],
            'Actions': [
                'Routine vital signs, Standard care',
                'Increase monitoring, Consider additional tests',
                'Immediate physician review, Prepare interventions'
            ]
        }
        
        st.table(pd.DataFrame(intervention_data))
        
        st.subheader("Case Study: Deterioration Detection")
        st.write("""
        **Scenario:** Patient shows gradual increase in heart rate and respiratory rate over 6 hours.
        
        **LSTM Detection:** 
        - Identifies subtle pattern changes before overt symptoms
        - Correlates multiple vital sign abnormalities
        - Provides early warning 2-4 hours before critical deterioration
        
        **Outcome:** Early intervention prevents ICU transfer and reduces hospital stay.
        """)

# Footer
st.markdown("---")
st.markdown("📈 **LSTM Patient Monitoring** | AI-powered early warning system for clinical deterioration")

if __name__ == "__main__":
    main()