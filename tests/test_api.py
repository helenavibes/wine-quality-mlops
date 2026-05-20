from fastapi.testclient import TestClient
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# Импортируем app
from api.app import app, load_model

# === ПРИНУДИТЕЛЬНО ЗАГРУЖАЕМ МОДЕЛЬ ПЕРЕД ТЕСТАМИ ===
print("Forcing model load for tests...")
load_model()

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