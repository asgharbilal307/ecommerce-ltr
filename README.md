# E-commerce LTR Pipeline

Learning-to-Rank pipeline for e-commerce product search re-ranking using
LambdaMART (XGBoost). Trains and compares pointwise, pairwise, and listwise
ranking models on the MSLR-WEB10K dataset, then serves the best model via
a production-ready FastAPI.

## Results

| Model | NDCG@5 | NDCG@10 | MRR | MAP |
|---|---|---|---|---|
| XGBRegressor (pointwise) | — | — | — | — |
| XGBRanker (pairwise) | — | — | — | — |
| LambdaMART default | — | — | — | — |
| **LambdaMART tuned** | **—** | **—** | **—** | **—** |

*(Fill in after running 03_model_training.ipynb)*

## Project structure

```
ecommerce-ltr/
├── data/
│   ├── MSLR-WEB10K/Fold1/     # train.txt, vali.txt, test.txt
│   └── processed/             # npz splits + feature_meta.json
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_training.ipynb
├── src/
│   ├── data_loader.py
│   ├── features.py
│   └── metrics.py
├── api/
│   ├── main.py
│   └── schemas.py
├── models/
│   ├── lambdamart_v1.0.joblib
│   └── lambdamart_v1.0.json
├── Dockerfile
├── requirements.txt
└── README.md
```

## Quickstart

### 1. Setup

```bash
conda create -n ecommerce-ltr python=3.10 -y
conda activate ecommerce-ltr
pip install -r requirements.txt
```

### 2. Dataset

Download MSLR-WEB10K from:
https://www.microsoft.com/en-us/research/project/mslr/

Or from Kaggle: search "MSLR WEB10K"

Place `train.txt`, `vali.txt`, `test.txt` inside `data/MSLR-WEB10K/Fold1/`.

### 3. Run notebooks in order

```bash
jupyter notebook
# Run: 01_eda.ipynb → 02_feature_engineering.ipynb → 03_model_training.ipynb
```

### 4. Serve the API

```bash
uvicorn api.main:app --reload
# Swagger UI: http://localhost:8000/docs
```

### 5. Docker

```bash
docker build -t ecommerce-ltr .
docker run -p 8000:8000 ecommerce-ltr
```

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/v1/rank` | Re-rank candidates for a query |
| POST | `/v1/rank/explain` | Re-rank + SHAP feature explanations |
| POST | `/v1/rank/batch` | Batch re-rank from JSONL upload |
| GET | `/health` | Liveness check |
| GET | `/model-info` | Model metadata + offline metrics |

### Example request

```bash
curl -X POST http://localhost:8000/v1/rank \
  -H "Content-Type: application/json" \
  -d '{
    "query_id": "q001",
    "candidates": [
      {"product_id": "p1", "features": {"f71": 1.2, "f75": 0.8, "f1": 3.0}},
      {"product_id": "p2", "features": {"f71": 0.3, "f75": 0.1, "f1": 1.0}},
      {"product_id": "p3", "features": {"f71": 0.9, "f75": 0.6, "f1": 2.5}}
    ],
    "top_k": 3
  }'
```

## What makes this project stand out

- **Three LTR paradigms compared** — pointwise, pairwise, listwise on the same dataset
- **NDCG optimised directly** — LambdaMART with `rank:ndcg` objective
- **SHAP explainability** — every ranked result can include feature-level explanations
- **Group-aware splits** — no query leaks across train/val/test
- **Production API** — versioned endpoints, Pydantic validation, batch scoring, Docker

## Tech stack

pandas · numpy · xgboost · shap · optuna · scikit-learn · fastapi · pydantic · joblib · Docker
