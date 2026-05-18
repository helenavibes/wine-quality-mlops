import pandas as pd
import joblib
import mlflow
import json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import os
import subprocess

from src.data import load_data
from src.config import config


def train_and_track():
    X_train, X_test, y_train, y_test = load_data()

    mlflow.set_tracking_uri(config["experiment"]["tracking_uri"])
    mlflow.set_experiment(config["experiment"]["project_name"])

    # Лучшая модель (Random Forest с лучшими параметрами)
    best_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        random_state=42
    )
    best_model.fit(X_train, y_train)

    # Сохраняем модель
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/model.pkl")

    # Сохраняем метаданные (метрики)
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    metrics = {
        'accuracy': accuracy,
        'report': report,
        'model_type': 'RandomForestClassifier',
        'parameters': {
            'n_estimators': 200,
            'max_depth': 15,
            'random_state': 42
        }
    }

    with open('model_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print("Model saved to models/model.pkl")
    print("Metrics saved to model_metrics.json")
    print(f"Test accuracy: {accuracy:.4f}")

    # === ОБЯЗАТЕЛЬНО: добавляем модель и метрики в DVC ===
    subprocess.run(["dvc", "add", "models/model.pkl"], check=True)
    subprocess.run(["dvc", "add", "model_metrics.json"], check=True)

    # Коммитим изменения в Git
    subprocess.run(["git", "add", "models/model.pkl.dvc", "model_metrics.json.dvc"], check=True)
    subprocess.run(["git", "commit", "-m", "Add model and metrics to DVC"], check=True)

    # Пушим в DVC remote
    subprocess.run(["dvc", "push"], check=True)

    return best_model, metrics


if __name__ == "__main__":
    train_and_track()