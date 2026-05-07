import pytest
from fastapi.testclient import TestClient
import sys
import os
import joblib
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from api.app import app


# Подменяем загрузку модели для тестов
@pytest.fixture(scope="session", autouse=True)
def mock_model():
    """Создаёт фиктивную модель для тестов, если реальной нет"""
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    # Обучаем на простых данных
    X = np.random.rand(100, 11)
    y = np.random.randint(0, 10, 100)
    model.fit(X, y)

    # Сохраняем во временный файл и подменяем путь
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")

    # Перезагружаем приложение
    from api.app import load_model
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