# STEP 4: Streamlit UI for Medical Sentiment Analysis
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import time

# Page configuration
st.set_page_config(
    page_title="HealthAI Sentiment Analysis",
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
    .sentiment-positive {
        background-color: #d4edda;
        padding: 10px;
        border-radius: 5px;
        border-left: 5px solid #28a745;
    }
    .sentiment-negative {
        background-color: #f8d7da;
        padding: 10px;
        border-radius: 5px;
        border-left: 5px solid #dc3545;
    }
    .sentiment-neutral {
        background-color: #fff3cd;
        padding: 10px;
        border-radius: 5px;
        border-left: 5px solid #ffc107;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #dee2e6;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🏥 HealthAI - Patient Sentiment Analysis</h1>', unsafe_allow_html=True)
st.markdown("### Analyze patient feedback to improve healthcare services and patient experience")

# Sidebar
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2002/2002517.png", width=100)
st.sidebar.title("Navigation")
app_mode = st.sidebar.selectbox(
    "Choose Analysis Mode",
    ["Single Review Analysis", "Batch Analysis", "Dashboard Analytics"]
)

# API configuration
API_URL = "http://localhost:8000"

# Check API connection
@st.cache_data(ttl=300)
def check_api_health():
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

# Single Review Analysis
if app_mode == "Single Review Analysis":
    st.header("🔍 Single Review Analysis")
    
    # API health check
    if not check_api_health():
        st.error("❌ FastAPI server is not running. Please start the server first!")
        st.info("💡 Run this command in your terminal: `python src/03_fastapi_server.py`")
        st.stop()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📝 Enter Patient Review")
        review_text = st.text_area(
            "Patient Feedback:",
            height=150,
            placeholder="Example: The nursing staff was excellent but the waiting time was too long...",
            help="Enter detailed patient feedback for accurate sentiment analysis"
        )
        
        analyze_btn = st.button("🚀 Analyze Sentiment", type="primary")
    
    with col2:
        st.subheader("💡 Sample Reviews")
        sample_reviews = [
            "The doctors were very knowledgeable and caring during my treatment.",
            "Long waiting times and rude staff made my experience terrible.",
            "Hospital was clean but the food could be better.",
            "Emergency care saved my life! The staff was fantastic.",
            "Poor communication between doctors caused medication errors."
        ]
        
        for i, sample in enumerate(sample_reviews):
            if st.button(f"Sample {i+1}", key=f"sample_{i}"):
                st.session_state.sample_text = sample
    
    # Use sample text if selected
    if 'sample_text' in st.session_state:
        review_text = st.session_state.sample_text
    
    if analyze_btn and review_text:
        with st.spinner("🔬 Analyzing sentiment..."):
            try:
                # Call API
                response = requests.post(
                    f"{API_URL}/analyze-sentiment",
                    json={"text": review_text}
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # Display results
                    st.success("✅ Analysis Complete!")
                    
                    # Results in columns
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        sentiment_color = {
                            'positive': 'green',
                            'negative': 'red', 
                            'neutral': 'orange'
                        }
                        
                        st.metric(
                            "Overall Sentiment",
                            result['sentiment'].upper(),
                            delta=f"{result['confidence']:.1%} confidence"
                        )
                    
                    with col2:
                        st.metric(
                            "Confidence Score",
                            f"{result['confidence']:.1%}"
                        )
                    
                    with col3:
                        st.metric(
                            "Aspects Detected",
                            len(result['aspects'])
                        )
                    
                    # Sentiment visualization
                    st.subheader("📊 Sentiment Probabilities")
                    
                    # Create probability chart
                    prob_df = pd.DataFrame({
                        'Sentiment': list(result['probabilities'].keys()),
                        'Probability': list(result['probabilities'].values())
                    })
                    
                    fig = px.bar(
                        prob_df, 
                        x='Sentiment', 
                        y='Probability',
                        color='Sentiment',
                        color_discrete_map={
                            'positive': '#28a745',
                            'negative': '#dc3545', 
                            'neutral': '#ffc107'
                        },
                        text_auto='.1%'
                    )
                    fig.update_layout(
                        yaxis_tickformat='.0%',
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Detected aspects
                    if result['aspects']:
                        st.subheader("🔍 Detected Medical Aspects")
                        aspects_html = ""
                        for aspect in result['aspects']:
                            aspects_html += f"<span style='background-color: #e9ecef; padding: 5px 10px; margin: 2px; border-radius: 15px; display: inline-block;'>{aspect.replace('_', ' ').title()}</span>"
                        st.markdown(aspects_html, unsafe_allow_html=True)
                    
                    # Raw review with sentiment highlight
                    st.subheader("📋 Analysis Details")
                    sentiment_class = f"sentiment-{result['sentiment']}"
                    st.markdown(f'<div class="{sentiment_class}"><strong>Review:</strong> "{review_text}"</div>', unsafe_allow_html=True)
                    
                else:
                    st.error(f"❌ API Error: {response.status_code}")
                    
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to the API server. Please make sure it's running.")
            except Exception as e:
                st.error(f"❌ Analysis error: {str(e)}")

# Batch Analysis
elif app_mode == "Batch Analysis":
    st.header("📊 Batch Review Analysis")
    
    st.info("💡 Upload a CSV file with patient reviews or enter multiple reviews manually")
    
    tab1, tab2 = st.tabs(["📁 File Upload", "📝 Manual Input"])
    
    with tab1:
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.write("Preview:", df.head())
            
            if st.button("Analyze All Reviews"):
                st.info("Batch analysis feature would be implemented here")
    
    with tab2:
        st.text_area("Enter multiple reviews (one per line)", height=200)
        if st.button("Analyze Multiple Reviews"):
            st.info("Multiple review analysis would be implemented here")

# Dashboard Analytics
else:
    st.header("📈 Sentiment Analytics Dashboard")
    
    # Sample analytics data
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Reviews", "1,247", "12%")
    with col2:
        st.metric("Positive Rate", "68%", "5%")
    with col3:
        st.metric("Negative Rate", "15%", "-2%")
    with col4:
        st.metric("Avg. Response Time", "2.3h", "0.5h")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Sentiment distribution
        sentiment_data = pd.DataFrame({
            'Sentiment': ['Positive', 'Negative', 'Neutral'],
            'Count': [850, 187, 210]
        })
        
        fig1 = px.pie(
            sentiment_data, 
            values='Count', 
            names='Sentiment',
            color='Sentiment',
            color_discrete_map={
                'Positive': '#28a745',
                'Negative': '#dc3545',
                'Neutral': '#ffc107'
            }
        )
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        # Aspect analysis
        aspect_data = pd.DataFrame({
            'Aspect': ['Staff', 'Waiting Time', 'Facilities', 'Treatment', 'Billing'],
            'Mentions': [320, 280, 190, 150, 90]
        })
        
        fig2 = px.bar(
            aspect_data, 
            x='Mentions', 
            y='Aspect',
            orientation='h',
            color='Aspect'
        )
        st.plotly_chart(fig2, use_container_width=True)

# Footer
st.markdown("---")
st.markdown(
    "🏥 **HealthAI Sentiment Analysis** | "
    "Powered by Machine Learning | "
    "Improving Patient Experience"
)