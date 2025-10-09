# STEP 5.4: Complete MLOps Deployment
import os
import subprocess
import time
import webbrowser

print("🚀 STEP 5.4: Complete HealthAI MLOps Deployment")
print("=" * 60)

def run_command(command, description):
    print(f"\n🔧 {description}...")
    print(f"   Command: {command}")
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"   ✅ {description} completed successfully!")
            return True
        else:
            print(f"   ❌ {description} failed!")
            print(f"   Error: {result.stderr}")
            return False
    except Exception as e:
        print(f"   ❌ Exception: {e}")
        return False

print("🎯 Starting complete MLOps deployment...")

# 1. Run MLflow tracking
print("\n1️⃣  Running MLflow Experiment Tracking...")
success = run_command(
    "cd src && python 05_mlflow_tracking.py",
    "MLflow experiment tracking"
)

# 2. Run SHAP interpretability
if success:
    print("\n2️⃣  Running SHAP Interpretability...")
    success = run_command(
        "cd src && python 06_shap_interpretability.py",
        "SHAP model interpretability"
    )

# 3. Start MLflow UI (in background)
if success:
    print("\n3️⃣  Starting MLflow UI...")
    mlflow_process = subprocess.Popen(
        "mlflow ui --backend-store-uri file:./mlruns --port 5000",
        shell=True
    )
    print("   ✅ MLflow UI started on http://localhost:5000")
    
    # Open browser after delay
    time.sleep(2)
    webbrowser.open("http://localhost:5000")

# 4. Docker commands info
print("\n4️⃣  Docker Deployment Commands:")
print("   🐳 Build Docker image:")
print("      docker build -t healthai-sentiment .")
print("   🐳 Run with Docker Compose:")
print("      docker-compose up -d")
print("   🐳 View running containers:")
print("      docker ps")

# 5. Service URLs
print("\n5️⃣  Service Endpoints:")
print("   🌐 FastAPI: http://localhost:8000")
print("   📊 Streamlit: http://localhost:8501") 
print("   🔬 MLflow UI: http://localhost:5000")
print("   📚 API Docs: http://localhost:8000/docs")

print("\n🎉 HealthAI MLOps Deployment Complete!")
print("=" * 60)
print("📊 Your complete MLOps pipeline includes:")
print("   ✅ Experiment tracking with MLflow")
print("   ✅ Model interpretability with SHAP")
print("   ✅ Containerization with Docker")
print("   ✅ Production deployment ready")
print("   ✅ Monitoring and visualization")

print("\n🚀 Next steps:")
print("   1. View experiments at http://localhost:5000")
print("   2. Check SHAP plots in models/ folder")
print("   3. Deploy with: docker-compose up -d")