import pytest
from fastapi.testclient import TestClient
import sys
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Добавляем путь к корню проекта
sys.path.append(os.path.dirname(os.path.dirname(__file__)))


# СОЗДАЁМ ФИКТИВНУЮ МОДЕЛЬ ПЕРЕД ТЕСТАМИ
@pytest.fixture(scope="session", autouse=True)
def create_mock_model():
    """Создаёт фиктивную модель для тестов (если нет реальной)"""
    os.makedirs("models", exist_ok=True)
    model_path = "models/model.pkl"

    # Если модели нет — создаём фиктивную
    if not os.path.exists(model_path):
        print("Creating mock model for tests...")
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        # Обучаем на случайных данных
        X = np.random.rand(100, 11)
        y = np.random.randint(0, 10, 100)
        model.fit(X, y)
        joblib.dump(model, model_path)
        print(f"Mock model saved to {model_path}")

    # Перезагружаем приложение, чтобы оно подхватило модель
    from api.app import load_model
    load_model()

    yield

    # Очистка после тестов (опционально)
    # if os.path.exists(model_path):
    #     os.remove(model_path)


# Импортируем app ПОСЛЕ создания модели
from api.app import app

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