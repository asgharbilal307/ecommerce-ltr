from pydantic import BaseModel, Field
from typing import Optional


class ProductCandidate(BaseModel):
    product_id: str
    features: dict[str, float] = Field(
        description="Feature dict mapping feature name to value. "
                    "E.g. {'f1': 0.3, 'f71': 1.2, 'feat_bm25_rank': 5.0}"
    )


class RankedProduct(BaseModel):
    product_id: str
    rank: int
    relevance_score: float
    top_features: Optional[list[dict]] = Field(
        default=None,
        description="Top 3 SHAP features (only in /explain endpoint)"
    )
    shap_score: Optional[float] = Field(
        default=None,
        description="Sum of SHAP values for this doc"
    )


class RankRequest(BaseModel):
    query_id: str
    candidates: list[ProductCandidate]
    top_k: Optional[int] = Field(
        default=None,
        description="Return only top-k results. Defaults to all candidates."
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "query_id": "q001",
                "candidates": [
                    {"product_id": "p1", "features": {"f71": 1.2, "f75": 0.8}},
                    {"product_id": "p2", "features": {"f71": 0.3, "f75": 0.1}},
                ],
                "top_k": 2,
            }
        }
    }


class RankResponse(BaseModel):
    query_id: str
    ranked_results: list[RankedProduct]
    model_version: str
    latency_ms: float


class BatchSummary(BaseModel):
    total_queries: int
    total_docs: int
    avg_latency_ms: float


class BatchRankResponse(BaseModel):
    results: list[RankResponse]
    summary: BatchSummary
