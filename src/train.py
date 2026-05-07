import pandas as pd
import joblib
import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import os

from src.data import load_data
from src.config import config


def train_and_track():
    # Загружаем данные
    X_train, X_test, y_train, y_test = load_data()

    # Настройка MLflow
    mlflow.set_tracking_uri(config["experiment"]["tracking_uri"])
    mlflow.set_experiment(config["experiment"]["project_name"])

    # Эксперименты с Logistic Regression
    for C in config["models"]["logistic_regression"]["C"]:
        for max_iter in config["models"]["logistic_regression"]["max_iter"]:
            with mlflow.start_run(run_name=f"LogReg_C={C}_iter={max_iter}"):
                model = LogisticRegression(C=C, max_iter=max_iter, random_state=42)
                model.fit(X_train, y_train)

                y_pred = model.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)

                mlflow.log_params({"model": "LogisticRegression", "C": C, "max_iter": max_iter})
                mlflow.log_metric("accuracy", accuracy)
                mlflow.sklearn.log_model(model, "model")

                print(f"LogReg C={C}, iter={max_iter}: accuracy={accuracy:.4f}")

    # Эксперименты с Random Forest
    for n_estimators in config["models"]["random_forest"]["n_estimators"]:
        for max_depth in config["models"]["random_forest"]["max_depth"]:
            with mlflow.start_run(run_name=f"RF_n={n_estimators}_depth={max_depth}"):
                model = RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=42
                )
                model.fit(X_train, y_train)

                y_pred = model.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)

                mlflow.log_params({"model": "RandomForest", "n_estimators": n_estimators, "max_depth": max_depth})
                mlflow.log_metric("accuracy", accuracy)
                mlflow.sklearn.log_model(model, "model")

                print(f"RF n={n_estimators}, depth={max_depth}: accuracy={accuracy:.4f}")

    # Сохраняем лучшую модель (пример - RandomForest с лучшими параметрами)
    best_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    best_model.fit(X_train, y_train)

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/model.pkl")

    # Добавляем модель в DVC
    # os.system("dvc add models/model.pkl")

    return best_model


if __name__ == "__main__":
    train_and_track()