"""
Feature engineering for MSLR-WEB10K LTR pipeline.

MSLR-WEB10K has 136 pre-computed features. This module adds:
  - Query-level normalization (z-score within each query group)
  - Interaction features (title x body score products)
  - Rank-based features (BM25 pre-rank position)
  - Aggregate features (query-level mean/std of each raw feature)

Feature groups in MSLR-WEB10K (from the dataset paper):
  f1–f5    : Covered query term number (body, anchor, title, url, whole doc)
  f6–f10   : Covered query term ratio
  f11–f15  : Stream length
  f16–f20  : IDF (body, anchor, title, url, whole doc)
  f21–f25  : Sum of TF (body, anchor, title, url, whole doc)
  f26–f30  : Min of TF
  f31–f35  : Max of TF
  f36–f40  : Mean of TF
  f41–f45  : Variance of TF
  f46–f50  : Sum of TF-IDF
  f51–f55  : Min of TF-IDF
  f56–f60  : Max of TF-IDF
  f61–f65  : Mean of TF-IDF
  f66–f70  : Variance of TF-IDF
  f71–f75  : BM25
  f76–f80  : LMIR.ABS
  f81–f85  : LMIR.DIR
  f86–f90  : LMIR.JM
  f91–f95  : Number of slash in URL, length of URL, inlink number,
             outlink number, PageRank, HostRank
  f96–f100 : Quality score variants
  f101–f105: Query-doc similarity variants
  f106–f110: Number of child pages
  f111–f136: Additional doc/query statistics
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Tuple

FEAT_COLS = [f'f{i}' for i in range(1, 137)]

# Semantically meaningful feature groups
BM25_COLS        = [f'f{i}' for i in range(71, 76)]   # f71-f75
TF_IDF_SUM_COLS  = [f'f{i}' for i in range(46, 51)]   # f46-f50
TF_SUM_COLS      = [f'f{i}' for i in range(21, 26)]   # f21-f25
IDF_COLS         = [f'f{i}' for i in range(16, 21)]   # f16-f20
LMIR_COLS        = [f'f{i}' for i in range(76, 91)]   # f76-f90
COVERAGE_COLS    = [f'f{i}' for i in range(1, 6)]     # f1-f5
STREAM_LEN_COLS  = [f'f{i}' for i in range(11, 16)]   # f11-f15

# Field indices within each group (0=body,1=anchor,2=title,3=url,4=whole)
BODY_IDX, ANCHOR_IDX, TITLE_IDX, URL_IDX, WHOLE_IDX = 0, 1, 2, 3, 4


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cross-field interaction features.

    Interactions capture cases where a document scores well on
    multiple fields simultaneously — a stronger relevance signal.
    """
    df = df.copy()

    # BM25: title × body product (high when both match)
    bm25_title = f'f{71 + TITLE_IDX}'   # f73
    bm25_body  = f'f{71 + BODY_IDX}'    # f71
    bm25_whole = f'f{71 + WHOLE_IDX}'   # f75
    df['feat_bm25_title_x_body'] = df[bm25_title] * df[bm25_body]
    df['feat_bm25_title_x_whole'] = df[bm25_title] * df[bm25_whole]

    # TF-IDF: title × body
    tfidf_title = f'f{46 + TITLE_IDX}'  # f48
    tfidf_body  = f'f{46 + BODY_IDX}'   # f46
    df['feat_tfidf_title_x_body'] = df[tfidf_title] * df[tfidf_body]

    # Coverage ratio: covered terms / stream length (per field)
    for i, field in enumerate(['body', 'anchor', 'title', 'url', 'whole']):
        cov_col = f'f{1 + i}'    # f1-f5
        len_col = f'f{11 + i}'   # f11-f15
        df[f'feat_coverage_ratio_{field}'] = (
            df[cov_col] / (df[len_col] + 1e-9)
        ).clip(0, 1)

    # BM25 field agreement: how consistent scores are across fields
    df['feat_bm25_field_std'] = df[BM25_COLS].std(axis=1)
    df['feat_bm25_field_mean'] = df[BM25_COLS].mean(axis=1)

    return df


def add_query_level_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-query aggregate statistics as features.

    These capture how a document compares to other candidates
    in the same query — critical for ranking (not just scoring).
    """
    df = df.copy()
    key_feats = BM25_COLS + TF_IDF_SUM_COLS + ['f91', 'f92', 'f95']

    agg_rows = []
    for qid, group in df.groupby('query_id'):
        stats = {}
        for col in key_feats:
            vals = group[col]
            stats[f'q_{col}_mean'] = vals.mean()
            stats[f'q_{col}_std']  = vals.std() + 1e-9
            stats[f'q_{col}_max']  = vals.max()
        stats['query_id'] = qid
        agg_rows.append(stats)

    agg_df = pd.DataFrame(agg_rows)
    df = df.merge(agg_df, on='query_id', how='left')

    # Z-score: how far above/below query mean is this doc?
    for col in key_feats:
        df[f'feat_z_{col}'] = (
            (df[col] - df[f'q_{col}_mean']) / df[f'q_{col}_std']
        ).clip(-5, 5)
        # Rank within query (percentile)
        df[f'feat_pct_{col}'] = df.groupby('query_id')[col].rank(pct=True)

    # Drop intermediate aggregate columns (keep only z-scores and pcts)
    agg_cols = [c for c in df.columns
                if c.startswith('q_') and not c.startswith('feat_')]
    df = df.drop(columns=agg_cols)

    return df


def add_bm25_prerank_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Add BM25 pre-rank position as a feature.

    In a real search system, candidates arrive pre-sorted by BM25.
    This feature tells the model the initial rank — a strong prior.
    """
    df = df.copy()
    bm25_whole = 'f75'
    df['feat_bm25_rank'] = df.groupby('query_id')[bm25_whole].rank(
        ascending=False, method='first'
    )
    # Normalize rank to [0, 1] within each query
    df['feat_bm25_rank_norm'] = df.groupby('query_id')['feat_bm25_rank'].transform(
        lambda x: (x - 1) / (len(x) - 1 + 1e-9)
    )
    return df


def get_all_feature_cols(df: pd.DataFrame) -> list:
    """Return all feature column names (raw + engineered)."""
    return [c for c in df.columns
            if c.startswith('f') and c[1:].isdigit()
            or c.startswith('feat_')]


def engineer_features(df: pd.DataFrame,
                       add_interactions: bool = True,
                       add_query_stats: bool = True,
                       add_prerank: bool = True) -> pd.DataFrame:
    """Full feature engineering pipeline.

    Args:
        df:               DataFrame from data_loader.parse_mslr_fast
        add_interactions: Whether to add cross-field interaction features
        add_query_stats:  Whether to add query-level z-score features
        add_prerank:      Whether to add BM25 pre-rank position feature

    Returns:
        DataFrame with all original + engineered features
    """
    print(f"Input:  {len(df):,} rows, {len(FEAT_COLS)} raw features")

    if add_interactions:
        df = add_interaction_features(df)
        print(f"After interactions : {len(get_all_feature_cols(df))} features")

    if add_prerank:
        df = add_bm25_prerank_feature(df)
        print(f"After BM25 prerank : {len(get_all_feature_cols(df))} features")

    if add_query_stats:
        df = add_query_level_features(df)
        print(f"After query stats  : {len(get_all_feature_cols(df))} features")

    all_feats = get_all_feature_cols(df)
    n_engineered = len(all_feats) - len(FEAT_COLS)
    print(f"\nTotal features: {len(all_feats)} "
          f"({len(FEAT_COLS)} raw + {n_engineered} engineered)")
    return df


def build_feature_matrix(df: pd.DataFrame,
                          feature_cols: list = None) -> np.ndarray:
    """Extract feature matrix as float32 numpy array."""
    if feature_cols is None:
        feature_cols = get_all_feature_cols(df)
    X = df[feature_cols].values.astype(np.float32)
    # Replace any NaN/inf that snuck in
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
    return X


def drop_low_variance(df: pd.DataFrame,
                       threshold: float = 0.01) -> Tuple[pd.DataFrame, list]:
    """Drop features with near-zero variance.

    Returns:
        (filtered_df, dropped_cols)
    """
    feat_cols = get_all_feature_cols(df)
    stds = df[feat_cols].std()
    drop_cols = stds[stds < threshold].index.tolist()
    if drop_cols:
        print(f"Dropping {len(drop_cols)} low-variance features: {drop_cols}")
        df = df.drop(columns=drop_cols)
    else:
        print("No low-variance features to drop.")
    return df, drop_cols
