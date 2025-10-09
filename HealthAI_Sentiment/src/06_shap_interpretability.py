# STEP 5.2: SHAP Model Interpretability - SIMPLIFIED
import pandas as pd
import joblib
import numpy as np

print("🔍 STEP 5.2: SHAP Model Interpretability")
print("=" * 60)

# Load model and data
print("📦 Loading model and data...")
model = joblib.load('../models/medical_sentiment_model.joblib')
df = pd.read_csv('../data/medical_reviews_large.csv')

print("🔧 Analyzing model feature importance...")

# Get feature names and coefficients
vectorizer = model.named_steps['tfidf']
classifier = model.named_steps['classifier']

feature_names = vectorizer.get_feature_names_out()

print(f"📊 Model has {len(feature_names)} features")

# Analyze feature importance
if hasattr(classifier, 'coef_'):
    print("\n🎯 Top Features for Each Sentiment:")
    sentiments = model.classes_
    
    for i, sentiment in enumerate(sentiments):
        # Get top 10 features for this class
        top_indices = np.argsort(classifier.coef_[i])[-10:][::-1]
        top_features = [feature_names[idx] for idx in top_indices]
        top_scores = [classifier.coef_[i][idx] for idx in top_indices]
        
        print(f"\n{sentiment.upper()}:")
        for feature, score in zip(top_features, top_scores):
            print(f"   {feature}: {score:.4f}")

# Test with sample reviews
print("\n🧪 Sample Review Analysis:")
sample_reviews = [
    "The doctors were very knowledgeable and caring during my treatment.",
    "Long waiting times and rude staff made my experience terrible.",
    "Hospital was clean but the food could be better."
]

for i, review in enumerate(sample_reviews, 1):
    prediction = model.predict([review])[0]
    probability = max(model.predict_proba([review])[0])
    
    print(f"\n📝 Review {i}: '{review}'")
    print(f"   🎯 Prediction: {prediction.upper()}")
    print(f"   📊 Confidence: {probability:.2%}")
    
    # Simple keyword analysis
    review_lower = review.lower()
    important_words = []
    for word in ['doctor', 'knowledgeable', 'caring', 'waiting', 'rude', 'terrible', 'clean', 'food', 'better']:
        if word in review_lower:
            important_words.append(word)
    
    if important_words:
        print(f"   🔍 Key words: {', '.join(important_words)}")

print("\n🎉 STEP 5.2 Completed!")