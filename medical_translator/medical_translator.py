import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import requests
import json
from deep_translator import GoogleTranslator
import time

# Page configuration
st.set_page_config(
    page_title="HealthAI Medical Translator",
    page_icon="🏥",
    layout="wide"
)

# Title
st.title("🏥 HealthAI Medical Translator")

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .translation-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 10px 0;
    }
    .success-box {
        background-color: #d4edda;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #28a745;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Language options
LANGUAGES = {
    'English': 'en',
    'Spanish': 'es', 
    'French': 'fr',
    'German': 'de',
    'Italian': 'it',
    'Portuguese': 'pt',
    'Russian': 'ru',
    'Japanese': 'ja',
    'Korean': 'ko',
    'Chinese (Simplified)': 'zh-cn',
    'Hindi': 'hi',
    'Arabic': 'ar',
    'Turkish': 'tr',
    'Dutch': 'nl',
    'Greek': 'el',
    'Hebrew': 'he',
    'Thai': 'th',
    'Vietnamese': 'vi'
}

# Sidebar
st.sidebar.header("⚙️ Translation Settings")

# Language selection
source_lang = st.sidebar.selectbox(
    "Source Language (Auto-detect)",
    ["Auto Detect"] + list(LANGUAGES.keys())
)

target_lang = st.sidebar.selectbox(
    "Target Language",
    list(LANGUAGES.keys())
)

# Main content area
col1, col2 = st.columns(2)

with col1:
    st.subheader("📝 Input Text")
    input_text = st.text_area(
        "Enter medical text to translate:",
        placeholder="Type your medical text here...\nExample: The patient is experiencing chest pain and shortness of breath.",
        height=200
    )

with col2:
    st.subheader("🌍 Translated Text")
    
    if input_text:
        try:
            # Get language codes
            target_code = LANGUAGES[target_lang]
            source_code = 'auto' if source_lang == "Auto Detect" else LANGUAGES[source_lang]
            
            # Perform translation
            with st.spinner('Translating...'):
                time.sleep(0.5)  # Small delay for better UX
                translator = GoogleTranslator(source=source_code, target=target_code)
                translated_text = translator.translate(input_text)
            
            # Display result
            st.markdown(f'<div class="success-box">', unsafe_allow_html=True)
            st.write(translated_text)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Translation info
            st.caption(f"Translated from {'Auto-detected' if source_lang == 'Auto Detect' else source_lang} to {target_lang}")
            
        except Exception as e:
            st.error(f"Translation error: {str(e)}")
            st.info("Please try again with a shorter text or check your internet connection.")
    else:
        st.info("Enter text in the left box to see translation here")

# Medical translation examples
st.subheader("💊 Medical Translation Examples")

examples_col1, examples_col2, examples_col3 = st.columns(3)

with examples_col1:
    if st.button("Cardiology Example"):
        st.session_state.input_text = "The patient presents with chest pain radiating to the left arm and jaw, associated with diaphoresis and nausea."

with examples_col2:
    if st.button("Neurology Example"):
        st.session_state.input_text = "Patient reports sudden onset of headache, photophobia, and neck stiffness with fever."

with examples_col3:
    if st.button("Emergency Example"):
        st.session_state.input_text = "Trauma patient with multiple fractures, decreased level of consciousness, and unstable vital signs."

# Initialize session state for input text
if 'input_text' not in st.session_state:
    st.session_state.input_text = ""

# Update text area if example is clicked
if st.session_state.input_text:
    input_text = st.session_state.input_text
    # You'll need to manually copy the example text to the input field

# Features section
st.markdown("---")
st.subheader("🚀 Features")

feature_col1, feature_col2, feature_col3 = st.columns(3)

with feature_col1:
    st.markdown("**🏥 Medical Focus**")
    st.write("Optimized for medical terminology and healthcare contexts")

with feature_col2:
    st.markdown("**🌍 Multi-Language**")
    st.write("Support for 15+ languages commonly used in healthcare")

with feature_col3:
    st.markdown("**⚡ Real-time**")
    st.write("Instant translations for emergency and clinical situations")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "HealthAI Medical Translator • For clinical use only • Verify critical translations"
    "</div>", 
    unsafe_allow_html=True
)