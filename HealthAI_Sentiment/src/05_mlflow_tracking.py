# STEP 5.1: MLflow Experiment Tracking - SIMPLIFIED
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

print("🔬 STEP 5.1: MLflow Experiment Tracking")
print("=" * 60)

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
    print("✅ MLflow is available")
except ImportError:
    MLFLOW_AVAILABLE = False
    print("❌ MLflow not installed, skipping experiment tracking")
    print("💡 Install with: pip install mlflow")

# Load data and model
print("📊 Loading data and model...")
df = pd.read_csv('../data/medical_reviews_large.csv')
model = joblib.load('../models/medical_sentiment_model.joblib')

# Prepare data
X = df['review']
y = df['sentiment']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Evaluate model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"🎯 Model Accuracy: {accuracy:.2%}")

if MLFLOW_AVAILABLE:
    # Set up MLflow
    mlflow.set_tracking_uri("file:./../mlruns")
    mlflow.set_experiment("HealthAI-Sentiment-Analysis")
    
    with mlflow.start_run(run_name="Production-Model"):
        print("🚀 Starting MLflow experiment...")
        
        # Log parameters
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("vectorizer", "TF-IDF")
        mlflow.log_param("test_size", 0.2)
        
        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("train_samples", len(X_train))
        mlflow.log_metric("test_samples", len(X_test))
        
        # Log model
        mlflow.sklearn.log_model(model, "sentiment_model")
        
        print("✅ MLflow experiment completed!")
        print("💡 View with: mlflow ui --backend-store-uri file:./../mlruns")
else:
    print("📊 Model Evaluation Results:")
    print(classification_report(y_test, y_pred))

print("\n🎉 STEP 5.1 Completed!")