import streamlit as st
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import re
import json

# Page configuration
st.set_page_config(
    page_title="HealthAI Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS for chat interface
st.markdown("""
<style>
    .chat-container {
        max-height: 500px;
        overflow-y: auto;
        padding: 20px;
        background-color: #f8f9fa;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .user-message {
        background-color: #007bff;
        color: white;
        padding: 10px 15px;
        border-radius: 18px 18px 0 18px;
        margin: 5px 0;
        max-width: 70%;
        margin-left: auto;
        text-align: right;
    }
    .bot-message {
        background-color: #e9ecef;
        color: #333;
        padding: 10px 15px;
        border-radius: 18px 18px 18px 0;
        margin: 5px 0;
        max-width: 70%;
    }
    .emergency-message {
        background-color: #dc3545;
        color: white;
        padding: 10px 15px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 5px solid #ff6b7a;
    }
    .symptom-checker {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

class HealthcareChatbot:
    def __init__(self):
        self.medical_knowledge = self.load_medical_knowledge()
        self.symptom_checker = self.load_symptom_checker()
        self.drug_database = self.load_drug_database()
        
    def load_medical_knowledge(self):
        """Enhanced medical knowledge base"""
        return {
        "symptoms": {
            # ... existing symptoms ...
            "joint_pain": "Joint pain can be caused by arthritis, injury, or inflammatory conditions. Duration and location help diagnosis.",
            "leg_pain": "Leg pain may indicate musculoskeletal issues, nerve problems, or circulatory conditions.",
            "back_pain": "Back pain can be mechanical, disc-related, or referred from other organs.",
        },
        "conditions": {
            # ... existing conditions ...
            "arthritis": "Inflammation of joints causing pain and stiffness. Various types include osteoarthritis and rheumatoid arthritis.",
            "tendonitis": "Inflammation of tendons, often from overuse or injury.",
            "bursitis": "Inflammation of fluid-filled sacs that cushion joints.",
            "gout": "Form of arthritis characterized by severe pain, redness, and tenderness in joints.",
        },
        "treatments": {
            # ... existing treatments ...
            "physical_therapy": "Exercises and treatments to improve mobility and reduce pain.",
            "anti_inflammatory": "Medications to reduce inflammation and pain.",
            "joint_care": "Rest, ice, compression, and elevation for acute joint issues.",
        }
    }
        
    
    def load_symptom_checker(self):
     """Enhanced symptom checker logic"""
     return {
        # ... existing emergency symptoms ...
        "symptom_conditions": {
            # ... existing patterns ...
            "joint pain+swelling+stiffness": ["arthritis", "gout", "tendonitis"],
            "leg pain+swelling+redness": ["deep_vein_thrombosis", "cellulitis", "arthritis"],
            "back pain+leg pain+numbness": ["sciatica", "herniated_disc"],
            "joint pain+fever+rash": ["rheumatic_fever", "lupus"],
        },
        # ... rest remains same ...
    }
    
    def load_drug_database(self):
        """Load drug information database"""
        return {
            "paracetamol": {
                "uses": "Pain and fever relief",
                "dosage": "500-1000mg every 4-6 hours",
                "side_effects": "Rare at recommended doses",
                "precautions": "Do not exceed 4000mg per day"
            },
            "ibuprofen": {
                "uses": "Pain, inflammation, fever",
                "dosage": "200-400mg every 4-6 hours",
                "side_effects": "Stomach upset, increased bleeding risk",
                "precautions": "Take with food, avoid with kidney issues"
            },
            "aspirin": {
                "uses": "Pain, fever, anti-inflammatory",
                "dosage": "325-650mg every 4 hours",
                "side_effects": "Stomach irritation, bleeding risk",
                "precautions": "Not recommended for children"
            }
        }
    
    def analyze_symptoms(self, symptoms_text):
        """Analyze symptoms and provide recommendations"""
        symptoms = [s.strip().lower() for s in symptoms_text.split(',')]
        
        # Check for emergency symptoms
        emergency_found = []
        for symptom in symptoms:
            if symptom in self.symptom_checker["emergency_symptoms"]:
                emergency_found.append(symptom)
        
        if emergency_found:
            return {
                "urgency": "emergency",
                "message": f"🚨 EMERGENCY: Symptoms '{', '.join(emergency_found)}' require immediate medical attention. Call emergency services or go to the nearest hospital.",
                "recommendations": ["Call emergency services", "Do not delay seeking care"]
            }
        
        # Find matching condition patterns
        possible_conditions = []
        symptom_key = '+'.join(sorted(symptoms))
        
        if symptom_key in self.symptom_checker["symptom_conditions"]:
            possible_conditions = self.symptom_checker["symptom_conditions"][symptom_key]
        
        if possible_conditions:
            return {
                "urgency": "urgent",
                "message": f"Based on your symptoms, possible conditions include: {', '.join(possible_conditions)}. Please consult a healthcare professional.",
                "recommendations": ["Schedule doctor appointment", "Monitor symptoms", "Rest and hydrate"]
            }
        else:
            return {
                "urgency": "routine",
                "message": "Your symptoms don't match specific emergency patterns, but it's always best to consult a healthcare professional for proper diagnosis.",
                "recommendations": ["Schedule routine checkup", "Monitor symptoms", "Practice self-care"]
            }
    
    def get_drug_info(self, drug_name):
        """Get information about specific drugs"""
        drug_name = drug_name.lower()
        if drug_name in self.drug_database:
            info = self.drug_database[drug_name]
            return f"""
            **{drug_name.title()} Information:**
            - **Uses:** {info['uses']}
            - **Typical Dosage:** {info['dosage']}
            - **Side Effects:** {info['side_effects']}
            - **Precautions:** {info['precautions']}
            
            *Always consult a healthcare professional before taking any medication.*
            """
        else:
            return f"I don't have information about {drug_name}. Please consult a pharmacist or healthcare provider."
    
    def generate_response(self, user_input, chat_history):
        """Generate chatbot response based on user input"""
        user_input_lower = user_input.lower()
        
        # Greeting patterns
        if any(word in user_input_lower for word in ['hello', 'hi', 'hey', 'greetings']):
            return "Hello! I'm your HealthAI assistant. How can I help you today? You can ask about symptoms, medications, or general health questions."
        
        # Symptom analysis
        elif any(word in user_input_lower for word in ['symptom', 'pain', 'hurt', 'feel sick', 'not feeling well']):
            if 'symptom' in user_input_lower:
                return "Please describe your symptoms separated by commas (e.g., 'fever, cough, headache')."
            else:
                return "I can help analyze your symptoms. Please list them separated by commas."
        
        # Medication queries
        elif any(word in user_input_lower for word in ['medicine', 'drug', 'pill', 'medication', 'paracetamol', 'ibuprofen']):
            drug_match = re.search(r'(paracetamol|ibuprofen|aspirin|tylenol|advil)', user_input_lower)
            if drug_match:
                return self.get_drug_info(drug_match.group(1))
            else:
                return "Which medication would you like information about? I have data on common drugs like paracetamol, ibuprofen, and aspirin."
        
        # Appointment scheduling
        elif any(word in user_input_lower for word in ['appointment', 'schedule', 'see doctor', 'book']):
            return "I can help you understand when to see a doctor. For actual appointments, please contact your healthcare provider directly. Would you like me to analyze your symptoms first?"
        
        # Emergency detection
        elif any(word in user_input_lower for word in ['emergency', 'urgent', '911', 'ambulance', 'dying']):
            return "🚨 If this is a medical emergency, please call your local emergency number immediately! I'm an AI assistant and cannot provide emergency care."
        
        # General health advice
        elif any(word in user_input_lower for word in ['advice', 'tip', 'healthy', 'prevent']):
            tips = [
                "Stay hydrated by drinking plenty of water throughout the day.",
                "Get 7-9 hours of quality sleep each night.",
                "Exercise regularly - aim for 150 minutes of moderate activity per week.",
                "Eat a balanced diet rich in fruits, vegetables, and whole grains.",
                "Manage stress through meditation, deep breathing, or hobbies you enjoy.",
                "Don't smoke and limit alcohol consumption.",
                "Wash your hands frequently to prevent infections."
            ]
            return f"**General Health Tip:** {random.choice(tips)}"
        
        # Fallback response
        else:
            fallback_responses = [
                "I'm here to help with health-related questions. You can ask me about symptoms, medications, or general health advice.",
                "I specialize in healthcare information. Try asking about symptoms, drugs, or health tips.",
                "As a health assistant, I can help analyze symptoms, provide medication information, or offer health advice. What would you like to know?"
            ]
            return random.choice(fallback_responses)

# Initialize chatbot
@st.cache_resource
def load_chatbot():
    return HealthcareChatbot()

chatbot = load_chatbot()

def main():
    st.title("🤖 HealthAI Healthcare Chatbot")
    st.markdown("Your AI-powered medical assistant for symptom checking and health information")
    
    # Initialize session state for chat history
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    if 'current_symptoms' not in st.session_state:
        st.session_state.current_symptoms = ""
    
    # Sidebar
    st.sidebar.header("⚙️ Chatbot Settings")
    st.sidebar.info("This chatbot provides health information and symptom analysis")
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "🏥 Symptom Checker", "💊 Medication Info"])
    
    with tab1:
        st.header("💬 Health Chat")
        
        # Chat container
        chat_container = st.container()
        
        with chat_container:
            st.markdown('<div class="chat-container">', unsafe_allow_html=True)
            
            # Display chat history
            for message in st.session_state.chat_history:
                if message['type'] == 'user':
                    st.markdown(f'<div class="user-message">{message["content"]}</div>', unsafe_allow_html=True)
                else:
                    if message.get('urgency') == 'emergency':
                        st.markdown(f'<div class="emergency-message">{message["content"]}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="bot-message">{message["content"]}</div>', unsafe_allow_html=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        # User input
        col1, col2 = st.columns([4, 1])
        with col1:
            user_input = st.text_input("Type your message here...", key="user_input")
        with col2:
            send_button = st.button("Send", use_container_width=True)
        
        # Process user input
        if send_button and user_input:
            # Add user message to history
            st.session_state.chat_history.append({
                'type': 'user',
                'content': user_input,
                'timestamp': datetime.now()
            })
            
            # Special handling for symptom input
            if st.session_state.current_symptoms and ',' in user_input:
                # This is symptom input
                analysis = chatbot.analyze_symptoms(user_input)
                st.session_state.chat_history.append({
                    'type': 'bot',
                    'content': analysis['message'],
                    'urgency': analysis['urgency'],
                    'recommendations': analysis['recommendations']
                })
                st.session_state.current_symptoms = ""
            else:
                # Generate bot response
                response = chatbot.generate_response(user_input, st.session_state.chat_history)
                st.session_state.chat_history.append({
                    'type': 'bot',
                    'content': response,
                    'timestamp': datetime.now()
                })
            
            # Rerun to update display
            st.rerun()
        
        # Clear chat button
        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
    
    with tab2:
        st.header("🏥 Symptom Checker")
        st.markdown("""
        <div class="symptom-checker">
        <b>Important:</b> This tool is for informational purposes only and cannot replace professional medical advice. 
        In case of emergency, call your local emergency number immediately.
        </div>
        """, unsafe_allow_html=True)
        
        st.subheader("Describe Your Symptoms")
        symptom_input = st.text_area(
            "Enter symptoms separated by commas (e.g., 'fever, cough, headache, fatigue'):",
            height=100,
            placeholder="fever, cough, headache..."
        )
        
        if st.button("Analyze Symptoms", type="primary"):
            if symptom_input:
                with st.spinner("Analyzing symptoms..."):
                    analysis = chatbot.analyze_symptoms(symptom_input)
                    
                    st.subheader("Analysis Results")
                    
                    # Urgency indicator
                    urgency_colors = {
                        "emergency": "red",
                        "urgent": "orange", 
                        "routine": "green"
                    }
                    
                    st.markdown(f"**Urgency Level:** :{urgency_colors[analysis['urgency']]}[{analysis['urgency'].upper()}]")
                    st.write(analysis['message'])
                    
                    st.subheader("Recommendations")
                    for i, recommendation in enumerate(analysis['recommendations'], 1):
                        st.write(f"{i}. {recommendation}")
                    
                    # Add to chat history
                    st.session_state.chat_history.append({
                        'type': 'user',
                        'content': f"Symptoms: {symptom_input}",
                        'timestamp': datetime.now()
                    })
                    st.session_state.chat_history.append({
                        'type': 'bot', 
                        'content': analysis['message'],
                        'urgency': analysis['urgency'],
                        'recommendations': analysis['recommendations']
                    })
            else:
                st.warning("Please enter some symptoms to analyze.")
    
    with tab3:
        st.header("💊 Medication Information")
        st.write("Get information about common medications")
        
        drug_query = st.selectbox(
            "Select a medication:",
            ["Select...", "Paracetamol", "Ibuprofen", "Aspirin"]
        )
        
        if drug_query != "Select...":
            with st.spinner("Fetching medication information..."):
                drug_info = chatbot.get_drug_info(drug_query)
                st.markdown(drug_info)
        
        st.subheader("Important Disclaimer")
        st.warning("""
        **Medical Disclaimer:**
        - This information is for educational purposes only
        - Always consult healthcare professionals before taking any medication
        - Follow prescribed dosages and instructions
        - Report any side effects to your doctor immediately
        - Keep medications out of reach of children
        """)

# Footer
st.markdown("---")
st.markdown("🤖 **HealthAI Chatbot** | AI-powered healthcare assistance | Not a substitute for professional medical care")

if __name__ == "__main__":
    main()