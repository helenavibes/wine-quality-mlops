from fastapi.testclient import TestClient
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# === ДИАГНОСТИКА: Проверяем, что DVC реально скачал модель ===
import subprocess
print("\n=== Diagnostic ===")
print(f"Current dir: {os.getcwd()}")
print(f"models/ exists: {os.path.exists('models')}")
print(f"models/model.pkl exists: {os.path.exists('models/model.pkl')}")
if os.path.exists('models/model.pkl'):
    import joblib
    try:
        test_model = joblib.load('models/model.pkl')
        print(f"✅ Model file is VALID and loadable. Type: {type(test_model)}")
    except Exception as e:
        print(f"❌ Model file is CORRUPTED or unloadable: {e}")
else:
    print("❌ Model file is MISSING after dvc pull")

# Давайте также посмотрим, что именно скачал DVC
subprocess.run(["ls", "-la", "models/"])

print("=== End Diagnostic ===\n")

# Теперь импортируем app
from api.app import app

client = TestClient(app)

def test_healthcheck():
    response = client.get("/healthcheck")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] == True


def test_model_info():
    response = client.get("/model-info")
    assert response.status_code == 200
    assert "model_type" in response.json()
    assert "features" in response.json()


def test_predict():
    payload = {
        "fixed_acidity": 7.4,
        "volatile_acidity": 0.7,
        "citric_acid": 0.0,
        "residual_sugar": 1.9,
        "chlorides": 0.076,
        "free_sulfur_dioxide": 11.0,
        "total_sulfur_dioxide": 34.0,
        "density": 0.9978,
        "ph": 3.51,
        "sulphates": 0.56,
        "alcohol": 9.4
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "predicted_quality" in response.json()
    assert isinstance(response.json()["predicted_quality"], float)


def test_predict_invalid():
    response = client.post("/predict", json={})
    assert response.status_code == 422


def load_model():
    global model
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, "models", "model.pkl")

        print(f"Looking for model at: {model_path}")

        if os.path.exists(model_path):
            model = joblib.load(model_path)
            print(f"✅ Model loaded successfully")
            return True
        else:
            print(f"❌ model.pkl not found at {model_path}")
            return False
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False