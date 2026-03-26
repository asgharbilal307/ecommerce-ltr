import json
import time
import joblib
import numpy as np
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import shap

from api.schemas import (
    RankRequest, RankResponse, RankedProduct,
    BatchRankResponse, BatchSummary
)

MODEL_PATH = Path("models/lambdamart_v1.0.joblib")
META_PATH  = Path("models/lambdamart_v1.0.json")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model once on startup, clean up on shutdown."""
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. "
            "Run notebooks/03_model_training.ipynb first."
        )
    print(f"Loading model from {MODEL_PATH}...")
    state["model"]      = joblib.load(MODEL_PATH)
    state["explainer"]  = shap.TreeExplainer(state["model"])
    with open(META_PATH) as f:
        state["meta"]   = json.load(f)
    state["feat_names"] = state["meta"]["feature_names"]
    state["start_time"] = time.time()
    print(f"Model loaded: {state['meta']['version']}  "
          f"({state['meta']['num_features']} features)")
    yield
    state.clear()


app = FastAPI(
    title="E-commerce LTR API",
    description=(
        "Learning-to-Rank re-ranking API using LambdaMART (XGBoost). "
        "Takes a query ID + list of product candidates, returns them "
        "sorted by predicted relevance score."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_matrix(candidates, feat_names: list) -> np.ndarray:
    """Build float32 feature matrix from candidate list."""
    X = np.array(
        [[c.features.get(f, 0.0) for f in feat_names]
         for c in candidates],
        dtype=np.float32,
    )
    return np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)


def _rank_candidates(request: RankRequest, include_shap: bool = False) -> RankResponse:
    t0         = time.perf_counter()
    model      = state["model"]
    feat_names = state["feat_names"]

    if not request.candidates:
        raise HTTPException(status_code=400, detail="candidates list is empty")

    X      = _build_matrix(request.candidates, feat_names)
    scores = model.predict(X)
    ranked = np.argsort(scores)[::-1]
    top_k  = request.top_k or len(request.candidates)

    shap_vals = None
    if include_shap:
        shap_vals = state["explainer"].shap_values(X)

    results = []
    for pos, i in enumerate(ranked[:top_k]):
        item = RankedProduct(
            product_id      = request.candidates[i].product_id,
            rank            = pos + 1,
            relevance_score = round(float(scores[i]), 4),
        )
        if include_shap and shap_vals is not None:
            sv   = shap_vals[i]
            top3 = sorted(zip(feat_names, sv),
                          key=lambda x: abs(x[1]), reverse=True)[:3]
            item.top_features = [
                {"feature": f, "shap_value": round(float(v), 4)} for f, v in top3
            ]
            item.shap_score = round(float(sv.sum()), 4)
        results.append(item)

    return RankResponse(
        query_id       = request.query_id,
        ranked_results = results,
        model_version  = state["meta"]["version"],
        latency_ms     = round((time.perf_counter() - t0) * 1000, 2),
    )


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.post("/v1/rank", response_model=RankResponse, tags=["ranking"])
def rank(request: RankRequest):
    """Re-rank a list of product candidates for a query.

    Returns candidates sorted by predicted relevance score (descending).
    """
    return _rank_candidates(request, include_shap=False)


@app.post("/v1/rank/explain", response_model=RankResponse, tags=["ranking"])
def rank_explain(request: RankRequest):
    """Re-rank with SHAP explanations.

    Same as /v1/rank but each result includes the top 3 features
    contributing to its score (positive = pushes rank up).
    Slower than /v1/rank due to SHAP computation.
    """
    return _rank_candidates(request, include_shap=True)


@app.post("/v1/rank/batch", response_model=BatchRankResponse, tags=["ranking"])
async def rank_batch(file: UploadFile = File(...)):
    """Batch re-ranking from a JSONL file upload.

    Each line of the file should be a JSON object matching the
    RankRequest schema. Returns one RankResponse per line.
    """
    content = await file.read()
    lines   = [l.strip() for l in content.decode().splitlines() if l.strip()]

    if not lines:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    results    = []
    total_docs = 0
    latencies  = []

    for line in lines:
        try:
            req = RankRequest.model_validate_json(line)
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Invalid line: {e}")
        resp = _rank_candidates(req, include_shap=False)
        results.append(resp)
        total_docs += len(req.candidates)
        latencies.append(resp.latency_ms)

    return BatchRankResponse(
        results=results,
        summary=BatchSummary(
            total_queries  = len(results),
            total_docs     = total_docs,
            avg_latency_ms = round(float(np.mean(latencies)), 2),
        ),
    )


@app.get("/health", tags=["ops"])
def health():
    """Liveness check — confirms the model is loaded and the server is up."""
    return {
        "status":         "ok",
        "model_loaded":   "model" in state,
        "model_version":  state.get("meta", {}).get("version", "unknown"),
        "uptime_seconds": round(time.time() - state.get("start_time", time.time()), 1),
    }


@app.get("/model-info", tags=["ops"])
def model_info():
    """Returns full model metadata — algorithm, version, metrics, feature list."""
    return state.get("meta", {})
