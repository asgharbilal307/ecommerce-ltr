import numpy as np
import pandas as pd


def dcg_at_k(relevances: np.ndarray, k: int) -> float:
    """Discounted Cumulative Gain at k."""
    relevances = np.asarray(relevances[:k], dtype=float)
    if len(relevances) == 0:
        return 0.0
    discounts = np.log2(np.arange(2, len(relevances) + 2))
    return float(np.sum((2 ** relevances - 1) / discounts))


def ndcg_at_k(relevances: np.ndarray, k: int) -> float:
    """NDCG@k for a single query."""
    ideal = dcg_at_k(np.sort(relevances)[::-1], k)
    if ideal == 0:
        return 0.0
    return dcg_at_k(relevances, k) / ideal


def mean_ndcg(df: pd.DataFrame, score_col: str, k: int) -> float:
    """Average NDCG@k across all queries.

    Args:
        df:         DataFrame with columns query_id, label, <score_col>
        score_col:  Column name of predicted scores (higher = more relevant)
        k:          Cutoff rank
    """
    scores = []
    for _, group in df.groupby('query_id'):
        ranked = group.sort_values(score_col, ascending=False)
        scores.append(ndcg_at_k(ranked['label'].values, k))
    return float(np.mean(scores))


def mean_reciprocal_rank(df: pd.DataFrame, score_col: str,
                          threshold: int = 2) -> float:
    """MRR — position of the first relevant result (label >= threshold)."""
    rrs = []
    for _, group in df.groupby('query_id'):
        ranked = group.sort_values(score_col, ascending=False).reset_index(drop=True)
        hits = ranked[ranked['label'] >= threshold].index
        rrs.append(1.0 / (hits[0] + 1) if len(hits) else 0.0)
    return float(np.mean(rrs))


def mean_average_precision(df: pd.DataFrame, score_col: str,
                            threshold: int = 2) -> float:
    """MAP — mean average precision across queries."""
    aps = []
    for _, group in df.groupby('query_id'):
        ranked = group.sort_values(score_col, ascending=False).reset_index(drop=True)
        relevant = (ranked['label'] >= threshold).values
        if not relevant.any():
            aps.append(0.0)
            continue
        precision_at_k = []
        n_relevant = 0
        for i, rel in enumerate(relevant):
            if rel:
                n_relevant += 1
                precision_at_k.append(n_relevant / (i + 1))
        aps.append(float(np.mean(precision_at_k)))
    return float(np.mean(aps))


def per_query_ndcg(df: pd.DataFrame, score_col: str, k: int) -> pd.Series:
    """Return per-query NDCG@k as a Series indexed by query_id."""
    result = {}
    for qid, group in df.groupby('query_id'):
        ranked = group.sort_values(score_col, ascending=False)
        result[qid] = ndcg_at_k(ranked['label'].values, k)
    return pd.Series(result)
