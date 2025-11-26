# chatbot.py - FIXED VERSION
import streamlit as st
import re
import random
import joblib
import os
import pandas as pd
from datetime import datetime

# -------------------------
# Page config + CSS
# -------------------------
st.set_page_config(page_title="HealthAI Chatbot - Medical Dashboard",
                   page_icon="🏥", layout="wide")

st.markdown(
    """
    <style>
    .container { padding: 1rem 2rem; }
    .chat-container {
        max-height: 520px; overflow-y:auto; padding:16px; background:#ffffff; border-radius:8px;
        border:1px solid #e6e9ee;
    }
    .user-message { background:#0b5cff; color:white; padding:10px 14px; border-radius:14px 14px 2px 14px;
        margin:8px 0; display:block; margin-left:auto; max-width:78%; text-align:right; }
    .bot-message { background:#f1f5f9; color:#0f172a; padding:10px 14px; border-radius:14px 14px 14px 2px;
        margin:8px 0; display:block; max-width:78%; }
    .emergency { background:#dc3545; color:white; padding:10px 14px; border-radius:10px; margin:8px 0; }
    .high-emergency { background:#8b0000; color:white; padding:12px 16px; border-radius:10px; margin:8px 0; font-weight:bold; }
    .card { background:#fff; border-radius:10px; padding:12px; border:1px solid #e6e9ee; }
    .meta { color:#6b7280; font-size:0.9rem }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------
# Chatbot class (logic + data) - FIXED VERSION
# -------------------------
class HealthcareChatbot:
    def __init__(self):
        # Symptom list (priority to multi-word phrases)
        self.symptom_list = sorted([
            "chest pain", "shortness of breath", "severe bleeding", "high fever",
            "difficulty breathing", "unconscious", "fever", "cough", "loss of taste", 
            "loss of smell", "sore throat", "runny nose", "headache", "dizziness", 
            "nausea", "vomiting", "abdominal pain", "diarrhea", "constipation", 
            "back pain", "leg pain", "arm pain", "jaw pain", "shoulder pain",
            "joint pain", "swelling", "rash", "fatigue", "pain", "itching", 
            "numbness", "palpitations", "weakness"
        ], key=lambda s: -len(s))

        # Emergency symptoms
        self.emergency_symptoms = {
            "chest pain", "shortness of breath", "severe bleeding", 
            "unconscious", "difficulty breathing"
        }

        # Heart attack pattern symptoms
        self.heart_attack_symptoms = {"chest pain", "arm pain", "jaw pain", "shoulder pain"}

        # Rule based symptom combos -> conditions
        self.symptom_conditions = {
            "chest pain+dizziness": ["Possible cardiac issue (arrhythmia, ischemia)"],
            "chest pain+arm pain": ["Possible heart attack - EMERGENCY"],
            "chest pain+jaw pain": ["Possible heart attack - EMERGENCY"],
            "chest pain+shortness of breath": ["Cardiac or pulmonary emergency"],
            "fever+cough": ["Respiratory infection (flu, pneumonia, COVID-19)"],
            "fever+rash": ["Viral exanthem, allergic reaction"],
            "back pain+leg pain+numbness": ["Sciatica, herniated disc"],
            "joint pain+swelling": ["Arthritis (OA/RA), gout"],
            "leg pain+swelling+redness": ["Deep vein thrombosis (DVT)"],
            "abdominal pain+nausea+vomiting": ["Gastroenteritis, food poisoning"]
        }

        # Specific symptom explanations
        self.symptom_explanations = {
            "fever": "Fever commonly indicates infection or inflammation. Monitor temperature and stay hydrated.",
            "cough": "Cough may indicate respiratory infection, asthma, or irritation. Rest and stay hydrated.",
            "chest pain": "Chest pain can be serious. If severe, crushing, or radiates to arm/jaw, seek emergency care immediately.",
            "shortness of breath": "Shortness of breath may require urgent evaluation, especially if sudden or severe.",
            "headache": "Headache causes range from tension to migraines. Seek care if severe, sudden, or with vision changes.",
            "arm pain": "Arm pain with chest pain could indicate heart issues. Isolated arm pain may be muscular or nerve-related.",
            "leg pain": "Leg pain with swelling/redness could indicate blood clot. Otherwise may be muscular or joint issue.",
            "joint pain": "Joint pain may indicate arthritis, injury, or inflammation. Rest and consider anti-inflammatories.",
            "abdominal pain": "Abdominal pain varies from indigestion to serious conditions. Location and severity matter.",
            "back pain": "Back pain is common but seek care if with leg weakness, numbness, or bowel/bladder changes."
        }

        # Follow-up questions for better diagnosis
        self.follow_up_questions = {
            "chest pain": [
                "Does the pain radiate to your arm, jaw, or back?",
                "Are you experiencing shortness of breath or sweating?",
                "Do you have a history of heart problems?",
                "How long has the pain lasted?"
            ],
            "fever": [
                "What is your temperature?",
                "How long have you had fever?",
                "Do you have any other symptoms like cough or body aches?",
                "Have you traveled recently?"
            ],
            "arm pain": [
                "Is the pain in one or both arms?",
                "Do you also have chest pain or shortness of breath?",
                "Did you injure the arm recently?",
                "Is there any swelling or redness?"
            ]
        }

        # Drug database (unchanged - your existing database is good)
        self.drug_database = {
            "paracetamol": {
                "uses":"Pain and fever relief",
                "dosage":"500-1000 mg every 4-6 hours (adult typical); do not exceed 4000 mg/day",
                "side_effects":"Rare at recommended dose; liver risk in overdose",
                "precautions":"Avoid heavy alcohol use; check other meds for acetaminophen"
            },
            "ibuprofen": {
                "uses":"Pain, inflammation, fever",
                "dosage":"200-400 mg every 4-6 hours; max depends on formulation",
                "side_effects":"Stomach upset, increased bleeding risk, kidney effects",
                "precautions":"Take with food; avoid if active peptic ulcer or severe kidney disease"
            },
            # ... (rest of your drug database remains the same)
            "clopidogrel": {
                "uses":"Antiplatelet for stroke/MI prevention",
                "dosage":"75 mg once daily",
                "side_effects":"Bleeding",
                "precautions":"Combine with aspirin only when indicated; bleed risk"
            }
        }

    def extract_symptoms(self, text):
        """Extract symptoms from free text - IMPROVED VERSION"""
        if not text:
            return []
        text_l = text.lower()
        matched = []
        
        # First check for multi-word symptoms
        for symptom in self.symptom_list:
            pattern = r'\b' + re.escape(symptom) + r'\b'
            if re.search(pattern, text_l):
                matched.append(symptom)
                
        # Remove duplicates while preserving order
        seen = set()
        out = []
        for s in matched:
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out

    def assess_urgency(self, symptoms):
        """IMPROVED urgency assessment with better medical logic"""
        symptoms_lower = [s.lower() for s in symptoms]
        
        # Check for heart attack pattern (HIGHEST PRIORITY)
        if 'chest pain' in symptoms_lower:
            heart_related = any(pain in symptoms_lower for pain in ['arm pain', 'jaw pain', 'shoulder pain'])
            if heart_related:
                return "HIGH EMERGENCY", "🚨 POSSIBLE HEART ATTACK - Chest pain with arm/jaw pain could indicate cardiac emergency. Call emergency services IMMEDIATELY."
        
        # Check for other emergency symptoms
        emergency_found = [s for s in symptoms_lower if s in self.emergency_symptoms]
        if emergency_found:
            return "EMERGENCY", f"🚨 EMERGENCY detected: {', '.join(emergency_found)}. Seek immediate medical care or call emergency services."
        
        # Check for urgent combinations
        symptoms_key = "+".join(sorted(symptoms_lower))
        if symptoms_key in self.symptom_conditions:
            return "URGENT", f"Urgent: {', '.join(self.symptom_conditions[symptoms_key])}. Consult healthcare professional soon."
        
        return "ROUTINE", "Monitor symptoms and schedule routine checkup if persistent."

    def get_specific_recommendations(self, symptoms):
        """Provide SPECIFIC recommendations based on symptoms"""
        recommendations = []
        symptoms_lower = [s.lower() for s in symptoms]
        
        # Heart-related symptoms
        if 'chest pain' in symptoms_lower and any(pain in symptoms_lower for pain in ['arm pain', 'jaw pain']):
            return [
                "Call emergency services IMMEDIATELY",
                "Do not drive yourself to hospital",
                "Chew aspirin if available and not allergic",
                "Stay calm and rest while waiting for help"
            ]
        
        # Respiratory symptoms
        if any(s in symptoms_lower for s in ['fever', 'cough', 'shortness of breath']):
            recommendations.extend([
                "Monitor temperature regularly",
                "Stay hydrated with water and electrolytes",
                "Rest and avoid strenuous activity",
                "Use humidifier for cough relief",
                "Seek care if breathing becomes difficult"
            ])
        
        # Pain symptoms
        if any(s in symptoms_lower for s in ['headache', 'back pain', 'joint pain']):
            recommendations.extend([
                "Rest in comfortable position",
                "Apply ice or heat as appropriate",
                "Consider over-the-counter pain relief if suitable",
                "Avoid activities that worsen pain"
            ])
        
        # General recommendations
        if not recommendations:
            recommendations = [
                "Monitor symptoms for changes",
                "Stay hydrated and rest",
                "Schedule doctor appointment if symptoms persist beyond 3 days",
                "Seek immediate care if symptoms worsen suddenly"
            ]
        
        return recommendations[:4]  # Return top 4 recommendations

    def analyze_symptoms(self, input_symptoms):
        """IMPROVED symptom analysis with better logic"""
        # Normalize input into list
        if isinstance(input_symptoms, str):
            if ',' in input_symptoms:
                symptoms = [s.strip().lower() for s in input_symptoms.split(',') if s.strip()]
            else:
                symptoms = self.extract_symptoms(input_symptoms)
        elif isinstance(input_symptoms, list):
            symptoms = [s.strip().lower() for s in input_symptoms if s and isinstance(s, str)]
        else:
            symptoms = []

        if not symptoms:
            return {
                "urgency": "ROUTINE",
                "message": "I couldn't detect clear symptoms. Please describe them specifically or list them separated by commas (e.g., 'fever, cough, chest pain').",
                "recommendations": ["Provide clearer symptom description", "List main symptoms separated by commas"],
                "matched": []
            }

        # Assess urgency with improved logic
        urgency_level, urgency_message = self.assess_urgency(symptoms)
        
        # Get specific recommendations
        recommendations = self.get_specific_recommendations(symptoms)
        
        # Build detailed message
        explanation_parts = []
        for symptom in symptoms:
            if symptom in self.symptom_explanations:
                explanation_parts.append(self.symptom_explanations[symptom])
            else:
                explanation_parts.append(f"{symptom.capitalize()} should be evaluated by a healthcare professional if persistent or severe.")

        detailed_message = f"Detected symptoms: {', '.join(symptoms)}.\n\n" + " ".join(explanation_parts)
        
        # Add follow-up questions for non-emergencies
        follow_up = ""
        if urgency_level in ["ROUTINE", "URGENT"]:
            for symptom in symptoms:
                if symptom in self.follow_up_questions:
                    follow_up = "\n\n**To help assess better:** " + self.follow_up_questions[symptom][0]
                    break

        return {
            "urgency": urgency_level,
            "message": f"{urgency_message}\n\n{detailed_message}{follow_up}",
            "recommendations": recommendations,
            "matched": symptoms
        }

    def get_drug_info(self, query):
        """Get drug information - UNCHANGED (your version works well)"""
        q = query.strip().lower()
        if not q:
            return None
        if q in self.drug_database:
            d = self.drug_database[q]
            return {
                "name": q.title(),
                "uses": d["uses"],
                "dosage": d["dosage"],
                "side_effects": d["side_effects"],
                "precautions": d["precautions"]
            }
        # substring search
        matches = [k for k in self.drug_database.keys() if q in k]
        if len(matches) == 1:
            k = matches[0]
            d = self.drug_database[k]
            return {
                "name": k.title(),
                "uses": d["uses"],
                "dosage": d["dosage"],
                "side_effects": d["side_effects"],
                "precautions": d["precautions"]
            }
        elif len(matches) > 1:
            return {"multiple": [m.title() for m in matches]}
        else:
            return None

    def generate_response(self, user_input, chat_history=None):
        """IMPROVED response generation with better medical logic"""
        if not user_input or not isinstance(user_input, str):
            return "Please type a message."

        txt = user_input.strip().lower()

        # Greeting
        if any(g in txt for g in ["hello", "hi", "hey", "good morning", "good evening"]):
            return "Hello! I'm HealthAI — I can help analyze symptoms, give medication information (educational), and provide general health tips. How may I assist you?"

        # Medication direct mention
        drug_match = re.search(r'\b(paracetamol|ibuprofen|aspirin|amoxicillin|azithromycin|atorvastatin|metformin|omeprazole)\b', txt)
        if drug_match:
            info = self.get_drug_info(drug_match.group(1))
            if isinstance(info, dict) and "name" in info:
                return (f"**{info['name']}**\n\n**Uses:** {info['uses']}\n**Typical dosage:** {info['dosage']}\n**Side effects:** {info['side_effects']}\n**Precautions:** {info['precautions']}")

        # Emergency keywords
        if any(k in txt for k in ["911", "emergency", "ambulance", "help me", "urgent", "dying", "heart attack"]):
            return "🚨 If this is an emergency, call your local emergency number right away. I am not a replacement for emergency care."

        # If user lists symptoms or mentions symptom words, analyze with IMPROVED logic
        if "," in user_input or any(sym in txt for sym in self.symptom_list):
            analysis = self.analyze_symptoms(user_input)
            recs = "\n".join([f"- {r}" for r in analysis.get("recommendations", [])])
            return f"**Urgency:** {analysis['urgency']}\n\n{analysis['message']}\n\n**Recommendations:**\n{recs}"

        # General health tips
        if any(k in txt for k in ["advice", "tip", "healthy", "prevent"]):
            tips = [
                "Stay hydrated (8 glasses of water daily) and get 7-9 hours of quality sleep.",
                "Eat a balanced diet with plenty of vegetables, lean protein, and whole grains.",
                "Aim for 150 minutes of moderate exercise weekly for heart health.",
                "Manage stress through meditation, deep breathing, or enjoyable hobbies.",
                "Don't smoke and limit alcohol consumption for better long-term health."
            ]
            return f"**Health Tip:** {random.choice(tips)}"

        # Fallback
        fallbacks = [
            "I can help with symptom analysis, medication info, and general health tips. What would you like?",
            "Ask me about symptoms (e.g., 'fever, cough, chest pain'), or ask for medication info (e.g., 'paracetamol').",
            "You can describe your symptoms, ask about medications, or get health advice. How can I help?"
        ]
        return random.choice(fallbacks)

# -------------------------
# ML Model: loading helper - FIXED VERSION
# -------------------------
@st.cache_resource
def load_model(model_path: str | None = None):
    """
    Attempt to load a model from model_path. If model_path is None,
    auto-detect first matching file in current directory with extensions
    .joblib .pkl .pblib .model
    Returns the loaded model or None if not found/failed.
    """
    if model_path and model_path.strip():
        try:
            # FIXED: Use the provided model_path instead of hardcoded path
            model = joblib.load(model_path.strip())
            return model, os.path.basename(model_path.strip())
        except Exception as e:
            return None, f"error:{e}"

    # Auto-detect in current directory
    model_files = [f for f in os.listdir('.') if f.lower().endswith(('.joblib','.pkl','.pblib','.model'))]
    if not model_files:
        return None, None
    
    # Try loading the first model file found
    mf = model_files[0]
    try:
        model = joblib.load(mf)
        return model, mf
    except Exception as e:
        return None, f"error:{e}"

# -------------------------
# Cached chatbot instance
# -------------------------
@st.cache_resource
def get_chatbot():
    return HealthcareChatbot()

chatbot = get_chatbot()

# -------------------------
# Session state init
# -------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------------
# Layout - IMPROVED with better urgency display
# -------------------------
st.markdown("<div class='container'>", unsafe_allow_html=True)
st.markdown("## 🏥 HealthAI Medical Dashboard")

col_left, col_right = st.columns([3, 1])

# Right column: info & model load
with col_right:
    st.markdown("### Model & Info")
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("**HealthAI Chatbot** — Educational medical assistant")
    st.markdown("- Chat + symptom checker + medication info + optional ML prediction")
    st.markdown("- Not a replacement for professional medical advice")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Heart Disease Model (optional)")
    st.markdown("Provide a model file path (optional). If left blank, app tries to auto-detect a model file in the app folder.")
    model_path_input = st.text_input("Model path (optional):", placeholder="C:/path/to/model.joblib")
    
    model = None
    model_name = None
    if st.button("Load/Reload Model"):
        model, model_name = load_model(model_path_input.strip() or None)
        if model is None:
            if model_name is None:
                st.error("No model file found in directory and no path provided.")
            elif isinstance(model_name, str) and model_name.startswith("error:"):
                st.error(f"Failed to load model: {model_name[6:]}")
            else:
                st.error("Model load failed.")
        else:
            st.success(f"Model loaded: {model_name}")
            st.session_state["loaded_model"] = model
            st.session_state["loaded_model_name"] = model_name
    
    # Auto-detect on startup
    if "loaded_model" not in st.session_state:
        auto_model, auto_name = load_model(None)
        if auto_model:
            st.session_state["loaded_model"] = auto_model
            st.session_state["loaded_model_name"] = auto_name
            st.success(f"Auto-loaded model: {auto_name}")

# Left column: main tabs
with col_left:
    tab1, tab2, tab3, tab4 = st.tabs(["💬 Chat", "🏥 Symptom Checker", "💊 Medication Info", "❤️ Heart Disease Predictor"])

    # ---------- Chat Tab ----------
    with tab1:
        st.markdown("### 💬 Chat")
        st.markdown("<div class='chat-container'>", unsafe_allow_html=True)
        for msg in st.session_state.chat_history:
            if msg["type"] == "user":
                st.markdown(f"<div class='user-message'>{msg['content']}</div>", unsafe_allow_html=True)
            else:
                urgency = msg.get("urgency", "routine")
                if urgency == "HIGH EMERGENCY":
                    st.markdown(f"<div class='high-emergency'>{msg['content']}</div>", unsafe_allow_html=True)
                elif urgency == "EMERGENCY":
                    st.markdown(f"<div class='emergency'>{msg['content']}</div>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='bot-message'>{msg['content']}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Chat input form
        with st.form(key="chat_form", clear_on_submit=True):
            user_text = st.text_input("Type your message here...", placeholder="e.g., I have fever and cough", key="chat_form_input")
            submitted = st.form_submit_button("Send")
            if submitted and user_text and user_text.strip():
                st.session_state.chat_history.append({
                    "type": "user",
                    "content": user_text.strip(),
                    "ts": datetime.now().isoformat()
                })
                bot_reply = chatbot.generate_response(user_text, st.session_state.chat_history)
                
                # Determine urgency for styling
                urgency = "routine"
                if "HIGH EMERGENCY" in bot_reply:
                    urgency = "HIGH EMERGENCY"
                elif "EMERGENCY" in bot_reply or "🚨" in bot_reply:
                    urgency = "EMERGENCY"
                elif "Urgency: URGENT" in bot_reply:
                    urgency = "URGENT"
                
                st.session_state.chat_history.append({
                    "type": "bot",
                    "content": bot_reply,
                    "urgency": urgency,
                    "ts": datetime.now().isoformat()
                })
                st.rerun()

        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()

    # ---------- Symptom Checker ----------
    with tab2:
        st.markdown("### 🩺 Symptom Checker")
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("**Important:** This tool is informational only. For emergencies, call your local emergency number.")
        st.markdown("</div>", unsafe_allow_html=True)

        symptom_input = st.text_area("Describe your symptoms (free text or comma-separated):", height=140, placeholder="e.g., fever, cough, chest pain")
        if st.button("Analyze Symptoms"):
            if not symptom_input or not symptom_input.strip():
                st.warning("Please enter symptoms to analyze.")
            else:
                analysis = chatbot.analyze_symptoms(symptom_input)
                if not isinstance(analysis, dict) or "urgency" not in analysis:
                    st.error("Unable to analyze symptoms. Try rephrasing.")
                else:
                    # Display with appropriate urgency styling
                    urgency = analysis["urgency"]
                    if urgency == "HIGH EMERGENCY":
                        st.markdown(f"<div class='high-emergency'><h3>🚨 HIGH EMERGENCY</h3>{analysis['message']}</div>", unsafe_allow_html=True)
                    elif urgency == "EMERGENCY":
                        st.markdown(f"<div class='emergency'><h3>🚨 EMERGENCY</h3>{analysis['message']}</div>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"**Urgency:** {urgency}")
                        st.write(analysis["message"])
                    
                    st.subheader("Recommendations")
                    for i, r in enumerate(analysis.get("recommendations", []), 1):
                        st.write(f"{i}. {r}")

                    # Add to chat history
                    st.session_state.chat_history.append({
                        "type": "user",
                        "content": f"Symptoms: {symptom_input}",
                        "ts": datetime.now().isoformat()
                    })
                    st.session_state.chat_history.append({
                        "type": "bot",
                        "content": f"**Urgency:** {urgency}\n\n{analysis['message']}",
                        "urgency": urgency,
                        "ts": datetime.now().isoformat()
                    })
                    st.rerun()

    # ---------- Medication Info ----------
    with tab3:
        st.markdown("### 💊 Medication Information")
        st.markdown("Search for a medication to view uses, typical dosage, side effects and precautions.")
        med_query = st.text_input("Search medication (name):", placeholder="e.g., Paracetamol, Metformin")
        if st.button("Get Medication Info"):
            if not med_query or not med_query.strip():
                st.warning("Please enter a medication name.")
            else:
                info = chatbot.get_drug_info(med_query)
                if info is None:
                    st.info("No exact match found. Try a different name or check spelling.")
                    possible = [k.title() for k in chatbot.drug_database.keys() if med_query.strip().lower() in k]
                    if possible:
                        st.write("Possible matches:", ", ".join(possible))
                elif "multiple" in info:
                    st.write("Multiple matches:", ", ".join(info["multiple"]))
                else:
                    st.markdown(f"**{info['name']}**")
                    st.markdown(f"- **Uses:** {info['uses']}")
                    st.markdown(f"- **Typical Dosage:** {info['dosage']}")
                    st.markdown(f"- **Side Effects:** {info['side_effects']}")
                    st.markdown(f"- **Precautions:** {info['precautions']}")

    # ---------- Heart Disease Predictor ----------
    with tab4:
        st.markdown("### ❤️ Heart Disease Predictor (Optional ML model)")
        st.markdown("Provide model via right-side loader or place a model file (.joblib/.pkl/.pblib/.model) in this folder for auto-detect.")
        loaded_model = st.session_state.get("loaded_model", None)
        loaded_model_name = st.session_state.get("loaded_model_name", None)
        if loaded_model:
            st.success(f"Model ready: {loaded_model_name}")
        else:
            st.info("No prediction model loaded. You can load it from the right column or place a model file in the app folder.")
        st.markdown("---")
        st.markdown("**Enter patient features (13 parameters)** — values expected like classic Cleveland dataset.")
        with st.form(key="predict_form"):
            age = st.number_input("Age", min_value=1, max_value=120, value=50)
            sex = st.selectbox("Sex", ["Female", "Male"])
            cp = st.selectbox("Chest Pain Type", ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"])
            trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=120)
            chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=50, max_value=1000, value=200)
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", ["No", "Yes"])
            restecg = st.selectbox("Resting ECG Results", ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"])
            thalach = st.number_input("Max Heart Rate Achieved", min_value=30, max_value=250, value=150)
            exang = st.selectbox("Exercise Induced Angina?", ["No", "Yes"])
            oldpeak = st.number_input("ST Depression induced by exercise", min_value=0.0, max_value=10.0, value=1.0, format="%.2f")
            slope = st.selectbox("Slope of the peak exercise ST segment", ["Upsloping", "Flat", "Downsloping"])
            ca = st.selectbox("Number of major vessels colored (0-3)", [0,1,2,3])
            thal = st.selectbox("Thalassemia", ["Normal", "Fixed defect", "Reversible defect"])
            predict_btn = st.form_submit_button("Predict")

        if predict_btn:
            if not loaded_model:
                st.error("No model loaded. Please load a model from the right column or place a model file in the app folder.")
            else:
                # encode inputs
                sex_num = 1 if sex == "Male" else 0
                cp_map = ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"]
                cp_num = cp_map.index(cp)
                fbs_num = 1 if fbs == "Yes" else 0
                restecg_map = ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"]
                restecg_num = restecg_map.index(restecg)
                exang_num = 1 if exang == "Yes" else 0
                slope_map = ["Upsloping", "Flat", "Downsloping"]
                slope_num = slope_map.index(slope)
                thal_map = ["Normal", "Fixed defect", "Reversible defect"]
                thal_num = thal_map.index(thal)
                features = [age, sex_num, cp_num, trestbps, chol, fbs_num, restecg_num,
                            thalach, exang_num, oldpeak, slope_num, ca, thal_num]
                # create dataframe
                feature_names = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
                try:
                    X = pd.DataFrame([features], columns=feature_names)
                    model = loaded_model
                    # predict
                    pred = None
                    proba = None
                    try:
                        pred = model.predict(X)[0]
                    except Exception:
                        pred = model.predict(X.values)[0]
                    # probabilities if available
                    if hasattr(model, "predict_proba"):
                        try:
                            proba = model.predict_proba(X)
                            if isinstance(proba, (list, tuple)) and len(proba) > 0:
                                proba = proba[0]
                            else:
                                proba = proba[0]
                        except Exception:
                            proba = None
                    # display
                    if pred == 1:
                        st.error("🚨 High risk: Model predicts presence of heart disease.")
                        if proba is not None:
                            st.info(f"Confidence (disease): {proba[1]*100:.2f}%")
                    else:
                        st.success("✅ Low risk: Model predicts absence of heart disease.")
                        if proba is not None:
                            st.info(f"Confidence (no disease): {proba[0]*100:.2f}%")
                    st.subheader("Input features")
                    st.write(X.T)
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

# Footer / disclaimer
st.markdown("---")
st.markdown("**Disclaimer:** This chatbot and the model are for educational purposes only and do not replace professional medical care. In emergencies, call your local emergency services immediately.")
st.markdown("</div>", unsafe_allow_html=True)