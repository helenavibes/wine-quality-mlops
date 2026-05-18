import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import subprocess

app = FastAPI(title="Wine Quality API", description="API for predicting wine quality")

model = None


class WineFeatures(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    ph: float
    sulphates: float
    alcohol: float


def load_model():
    global model
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, "models", "model.pkl")

        # === ДОБАВЛЯЕМ DVC PULL ===
        print("Running dvc pull to get the latest model...")
        result = subprocess.run(["dvc", "pull"], cwd=base_dir, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"dvc pull failed: {result.stderr}")

        if os.path.exists(model_path):
            model = joblib.load(model_path)
            print(f"✅ Model loaded successfully from {model_path}")
            return True
        else:
            print(f"❌ model.pkl not found at {model_path}")
            return False
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False


@app.on_event("startup")
async def startup_event():
    load_model()


@app.get("/healthcheck")
async def healthcheck():
    if model is None:
        return {"status": "error", "reason": "model_not_loaded"}
    return {"status": "ok", "model_loaded": True}


@app.get("/model-info")
async def model_info():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "model_type": type(model).__name__,
        "features": list(WineFeatures.__annotations__.keys()),
        "target": "quality (0-10 scale)"
    }


@app.post("/predict")
async def predict(features: WineFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        input_data = pd.DataFrame([[
            features.fixed_acidity,
            features.volatile_acidity,
            features.citric_acid,
            features.residual_sugar,
            features.chlorides,
            features.free_sulfur_dioxide,
            features.total_sulfur_dioxide,
            features.density,
            features.ph,
            features.sulphates,
            features.alcohol
        ]], columns=[
            "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
            "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
            "pH", "sulphates", "alcohol"
        ])

        prediction = model.predict(input_data)
        quality = float(prediction[0])

        return {"predicted_quality": round(quality, 2)}

    except Exception as e:
        print(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


if __name__ == "__main__":
    load_model()