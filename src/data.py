import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_data():
    """Загружает данные и разделяет на train/test"""
    path = "data/winequality-red.csv"

    with open("config.yaml", "r") as f:
        params = yaml.safe_load(f)["data"]

    # Загружаем CSV с разделителем запятая (по умолчанию)
    df = pd.read_csv(path)

    X = df.drop("quality", axis=1)
    y = df["quality"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=params["test_size"],
        random_state=params["random_state"]
    )

    print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    load_data()