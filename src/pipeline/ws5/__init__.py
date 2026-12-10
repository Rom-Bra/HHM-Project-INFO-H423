"""Workstream 5 package exposing cleaning, features, segmentation, churn, next-purchase, and reporting."""

from .churn import (
    CHURN_FEATURE_COLS,
    ChurnBenchmarkResult,
    ChurnDataset,
    backtest_churn_coherence,
    prepare_churn_dataset,
    score_churn_risk,
    train_and_evaluate_churn,
)
from .cleaning import clean_customer_orders
from .features import build_customer_features, compute_adaptive_churn_window
from .next_purchase import (
    NEXT_ITEM_FEAT_COLS,
    NextPurchaseEvalResult,
    build_transaction_baskets,
    compute_concept_availability,
    evaluate_next_purchase,
    extract_fpgrowth_rules,
    predict_current_next_purchases,
)
from .reporting import (
    MARKETING_SEGMENT_COLS,
    analyze_pickup_points,
    build_marketing_table,
    export_ws5_results,
)
from .segmentation import (
    DEFAULT_CLUSTERING_FEATURES,
    DEFAULT_LOG_COLS,
    SegmentationResult,
    evaluate_kmeans_k,
    segment_customers,
)

__all__ = [
    "CHURN_FEATURE_COLS",
    "DEFAULT_CLUSTERING_FEATURES",
    "DEFAULT_LOG_COLS",
    "MARKETING_SEGMENT_COLS",
    "NEXT_ITEM_FEAT_COLS",
    "ChurnBenchmarkResult",
    "ChurnDataset",
    "NextPurchaseEvalResult",
    "SegmentationResult",
    "analyze_pickup_points",
    "backtest_churn_coherence",
    "build_customer_features",
    "build_marketing_table",
    "build_transaction_baskets",
    "clean_customer_orders",
    "compute_adaptive_churn_window",
    "compute_concept_availability",
    "evaluate_kmeans_k",
    "evaluate_next_purchase",
    "export_ws5_results",
    "extract_fpgrowth_rules",
    "predict_current_next_purchases",
    "prepare_churn_dataset",
    "score_churn_risk",
    "segment_customers",
    "train_and_evaluate_churn",
]
