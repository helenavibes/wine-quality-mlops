from fastapi.testclient import TestClient
import sys
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# Принудительно создаём модель перед импортом API
os.makedirs("models", exist_ok=True)
model_path = "models/model.pkl"

if not os.path.exists(model_path):
    print("Creating mock model...")
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    X = np.random.rand(100, 11)
    y = np.random.randint(0, 10, 100)
    model.fit(X, y)
    joblib.dump(model, model_path)
    print(f"Mock model saved to {model_path}")

# Теперь импортируем API (оно должно подхватить модель)
from api.app import app, load_model

# Перезагружаем модель для уверенности
load_model()

client = TestClient(app)


def test_healthcheck():
    response = client.get("/healthcheck")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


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