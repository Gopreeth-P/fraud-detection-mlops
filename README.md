# Fraud Detection MLOps

An end-to-end machine learning pipeline for fraud detection — covering training, experiment tracking, model serving via a REST API, drift monitoring, and containerisation. More of a learning project than a production system, but it's structured the way a real one would be.

---

## Stack

- **scikit-learn** — model training
- **MLflow** — experiment tracking + model registry
- **FastAPI + Uvicorn** — model serving
- **DVC** — data version control
- **Evidently** — data drift detection
- **Docker** — containerisation

---

## Project structure

```
fraud-detection-mlops/
├── src/
│   ├── train.py           # model training script
│   ├── api.py             # FastAPI app
│   └── monitor_drift.py   # drift detection
├── data/                  # tracked by DVC (not in git)
├── mlflow.db              # local MLflow backend
├── Dockerfile
├── requirements.txt
└── dvc.yaml
```

> The `data/` folder is managed by DVC so it won't be here after cloning — run `dvc pull` to get it (you'll need remote access).

---

## Running it locally

Just follow these steps
```bash
# Clone and set up
git clone https://github.com/Gopreeth-P/fraud-detection-mlops.git
cd fraud-detection-mlops
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Pull the dataset (requires DVC remote access)
dvc pull

# Train the model
cd src
python3 train.py

# Run the API
uvicorn api:app --reload
# Visit http://127.0.0.1:8000/docs

---
# Or run via Docker

```bash
cd ..
docker build -t fraud-detection-api .
docker run -p 8000:8000 fraud-detection-api

# View experiment tracking
mlflow ui --backend-store-uri sqlite:///mlflow.db

# Run drift detection
cd src
python3 monitor_drift.py
```

---

## What's next

- [ ] GitHub Actions CI/CD (auto-test and build on push)
- [ ] Public deployment with API key authentication
- [ ] SHAP-based model explainability

---

## Why this project

Built as a hands-on way to close the gap between "I can train a model" and "I understand how a model actually gets shipped" — the MLOps/deployment skills that come up repeatedly as an in-demand, often-missing skill for ML engineering roles.