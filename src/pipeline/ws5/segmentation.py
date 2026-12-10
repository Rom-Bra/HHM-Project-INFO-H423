"""K-Means customer segmentation and DBSCAN outlier detection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DEFAULT_CLUSTERING_FEATURES: list[str] = [
    "recency_days",
    "n_orders",
    "total_revenue_eur",
    "avg_basket_eur",
    "items_per_order",
    "avg_gap_days",
    "avg_discount",
    "bio_share",
    "category_entropy",
]

DEFAULT_LOG_COLS: list[str] = [
    "recency_days",
    "n_orders",
    "total_revenue_eur",
    "avg_basket_eur",
    "items_per_order",
    "avg_gap_days",
]


@dataclass
class SegmentationResult:
    customers: pd.DataFrame
    profiles: pd.DataFrame
    metadata: dict


def _prepare_clustering_matrix(
    df_features: pd.DataFrame,
    features: list[str],
    log_cols: list[str],
) -> tuple[np.ndarray, StandardScaler]:
    mat = df_features[features].copy()
    for col in log_cols:
        if col in mat.columns:
            mat[col] = np.log1p(mat[col].clip(lower=0))
    scaler = StandardScaler()
    return scaler.fit_transform(mat.values), scaler


def evaluate_kmeans_k(
    df_features: pd.DataFrame,
    features: list[str] | None = None,
    log_cols: list[str] | None = None,
    k_range: range = range(2, 9),
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute SSE (inertia) and Silhouette score across candidate cluster counts."""
    features = features or DEFAULT_CLUSTERING_FEATURES
    log_cols = DEFAULT_LOG_COLS if log_cols is None else log_cols
    X_scaled, _ = _prepare_clustering_matrix(df_features, features, log_cols)

    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        rows.append({"k": k, "sse": float(km.inertia_), "silhouette": float(silhouette_score(X_scaled, labels))})
    return pd.DataFrame(rows)


def _name_clusters(summary: pd.DataFrame) -> dict[int, str]:
    label_map: dict[int, str] = {}
    for rank, cid in enumerate(summary.index):
        row = summary.loc[cid]
        if rank == 0:
            label_map[cid] = "Champions / Big Baskets"
        elif row["recency_med"] > 60:
            label_map[cid] = "One-Time / Trial Buyers" if row["orders_med"] <= 2 else "Dormant Occasional"
        elif row["basket_med"] >= summary["basket_med"].median():
            label_map[cid] = "Loyal Big Baskets"
        else:
            label_map[cid] = "Regular Small Baskets"

    seen: dict[str, int] = {}
    for cid, name in list(label_map.items()):
        if name in seen:
            seen[name] += 1
            label_map[cid] = f"{name} ({seen[name]})"
        else:
            seen[name] = 1
    return label_map


def _summarize_clusters(out: pd.DataFrame) -> pd.DataFrame:
    return (
        out.groupby("cluster_id")
        .agg(
            n_customers=("user_id", "count"),
            recency_med=("recency_days", "median"),
            orders_med=("n_orders", "median"),
            revenue_med=("total_revenue_eur", "median"),
            basket_med=("avg_basket_eur", "median"),
            avg_discount=("avg_discount", "mean"),
            bio_share_mean=("bio_share", "mean"),
            regular_share=("regular_client", "mean"),
        )
        .sort_values(["revenue_med", "orders_med"], ascending=[False, False])
    )


def segment_customers(
    df_features: pd.DataFrame,
    k: int = 4,
    features: list[str] | None = None,
    log_cols: list[str] | None = None,
    dbscan_eps: float = 2.0,
    dbscan_min_samples: int = 10,
    random_state: int = 42,
) -> SegmentationResult:
    """Run K-Means customer segmentation and DBSCAN outlier detection in log/Z-score space."""
    features = features or DEFAULT_CLUSTERING_FEATURES
    log_cols = DEFAULT_LOG_COLS if log_cols is None else log_cols
    X_scaled, scaler = _prepare_clustering_matrix(df_features, features, log_cols)

    km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
    cluster_ids = km.fit_predict(X_scaled)
    db_labels = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples).fit_predict(X_scaled)

    out = df_features.copy()
    out["cluster_id"] = cluster_ids
    out["dbscan_cluster"] = db_labels
    out["is_dbscan_outlier"] = db_labels == -1

    summary = _summarize_clusters(out)
    label_map = _name_clusters(summary)
    out["segment"] = out["cluster_id"].map(label_map)
    summary["segment"] = summary.index.map(label_map)

    meta = {
        "k": k,
        "sse": float(km.inertia_),
        "silhouette": float(silhouette_score(X_scaled, cluster_ids)),
        "n_dbscan_outliers": int((db_labels == -1).sum()),
        "n_dbscan_clusters": int(len(set(db_labels) - {-1})),
        "features": features,
        "scaler": scaler,
        "kmeans_model": km,
    }
    return SegmentationResult(customers=out, profiles=summary.reset_index(), metadata=meta)
