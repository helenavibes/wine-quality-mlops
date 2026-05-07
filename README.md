# Wine Quality MLOps Project

## Project Structure
[опишите структуру]

wine-quality-mlops/
├── data/ # Dataset
├── models/ # Trained model
├── src/ # Training code
│ ├── data.py
│ ├── train.py
│ └── config.py
├── api/ # FastAPI service
│ └── app.py
├── tests/ # API tests
├── config.yaml # Configuration
├── requirements.txt
└── .gitlab-ci.yml # CI/CD pipeline


## Experiments Results

| Model | Best Parameters | Accuracy |
|-------|-----------------|----------|
| Logistic Regression | C=1.0, max_iter=200 | 0.55 |
| **Random Forest** | **n_estimators=200, max_depth=15** | **0.6656** |

**Best Model:** Random Forest

## How to Run

### 1. Install dependencies
```bash
conda create -n mlops_env python=3.9
conda activate mlops_env
pip install -r requirements.txt