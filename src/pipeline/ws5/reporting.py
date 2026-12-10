"""Pickup-point reconciliation, marketing table assembly, and WS5 artifact export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

MARKETING_SEGMENT_COLS: list[str] = [
    "user_id",
    "segment",
    "is_dbscan_outlier",
    "main_pickup_point",
    "n_pickup_points",
    "n_source_branches",
    "recency_days",
    "tenure_days",
    "n_orders",
    "total_revenue_eur",
    "avg_basket_eur",
    "items_per_order",
    "avg_gap_days",
    "churn_window_days",
    "recency_gap_ratio",
    "orders_30d",
    "orders_prev_30d",
    "avg_discount",
    "bio_share",
    "category_entropy",
    "suspect_line_share",
    "invalid_ean_share",
    "regular_client",
]


def _aggregate_global_hubs(pp_raw: pd.DataFrame, co_start: pd.Timestamp) -> pd.DataFrame:
    pp_all = pp_raw.copy()
    pp_all["order_date"] = pd.to_datetime(pp_all["order_date"]).dt.normalize()
    pp_all["global_revenue_line"] = pp_all["quantity_ordered"] * pp_all["new_price"]
    pp_comm = pp_all[pp_all["order_date"] >= co_start]

    agg_global = pp_all.groupby("pickup_point").agg(
        global_first_date=("order_date", "min"),
        global_last_date=("order_date", "max"),
        global_orders_total=("n_orders", "sum"),
        global_revenue_total=("global_revenue_line", "sum"),
    )
    agg_comm = pp_comm.groupby("pickup_point").agg(
        global_orders_period=("n_orders", "sum"),
        global_revenue_period=("global_revenue_line", "sum"),
    )
    return agg_global.join(agg_comm, how="outer")


def _aggregate_sample_hubs(orders_clean: pd.DataFrame) -> pd.DataFrame:
    agg_co = orders_clean.groupby("pickup_point").agg(
        sample_customers=("user_id", "nunique"),
        n_source_branches=("shop_branch", "nunique"),
        sample_orders=("order_id", "nunique"),
        sample_revenue=("revenue_eur", "sum"),
        bio_share=("bio_bool", "mean"),
        avg_discount=("discount_pct", "mean"),
    )
    agg_co["sample_avg_basket"] = agg_co["sample_revenue"] / agg_co["sample_orders"]
    return agg_co


def analyze_pickup_points(
    orders_clean: pd.DataFrame,
    pickup_point_orders_raw: pd.DataFrame,
    customer_segments: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Reconcile the 1,000-customer sample against 100% app sales in `pickup_point_orders` by hub."""
    res = _aggregate_global_hubs(pickup_point_orders_raw, orders_clean["order_date"].min()).join(
        _aggregate_sample_hubs(orders_clean), how="outer"
    )
    num_cols = res.select_dtypes(include="number").columns
    res[num_cols] = res[num_cols].fillna(0)
    res["sample_revenue_coverage"] = np.where(
        res["global_revenue_period"] > 0, res["sample_revenue"] / res["global_revenue_period"], 0.0
    )
    res["global_revenue_share_period"] = res["global_revenue_period"] / res["global_revenue_period"].sum()

    if customer_segments is not None and "segment" in customer_segments.columns:
        co_seg = orders_clean.assign(segment=orders_clean["user_id"].map(customer_segments.set_index("user_id")["segment"]))
        pivot_seg = (
            co_seg.groupby(["pickup_point", "segment"])["user_id"].nunique().unstack(fill_value=0).add_prefix("customers_")
        )
        res = res.join(pivot_seg, how="left")
        res[pivot_seg.columns] = res[pivot_seg.columns].fillna(0)

    return res.sort_values("global_revenue_period", ascending=False).reset_index()


def build_marketing_table(
    segmented_customers: pd.DataFrame,
    churn_scores: pd.DataFrame,
    next_purchase_preds: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble the consolidated per-customer table consumed by Streamlit and marketing actions."""
    return (
        segmented_customers[MARKETING_SEGMENT_COLS]
        .merge(churn_scores[["user_id", "churn_prob", "activity_status"]], on="user_id")
        .merge(next_purchase_preds, on="user_id")
        .sort_values("total_revenue_eur", ascending=False)
        .reset_index(drop=True)
    )


def _format_rules_for_export(fp_rules: pd.DataFrame) -> pd.DataFrame:
    rules_out = fp_rules.copy()
    if rules_out.empty:
        return rules_out
    rules_out["antecedents_str"] = rules_out["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    rules_out["consequents_str"] = rules_out["consequents"].apply(lambda s: ", ".join(sorted(s)))
    return rules_out[
        ["antecedents_str", "consequents_str", "support", "confidence", "lift", "cosine_is", "jaccard"]
    ]


def _build_ws5_meta(
    orders_clean: pd.DataFrame,
    eval_k: pd.DataFrame,
    churn_scores: pd.DataFrame,
    eval_next: pd.DataFrame,
    meta_seg: dict,
    tree_rules: str,
    ws1_source: str,
    ws6_source: str,
    churn_coherence: pd.DataFrame | None,
    concept_availability: pd.DataFrame | None,
) -> dict:
    flag_cols = [c for c in orders_clean.columns if c.startswith("flag_")]
    return {
        "ws1_source": ws1_source,
        "ws6_source": ws6_source,
        "n_order_lines": int(len(orders_clean)),
        "n_customers": int(orders_clean["user_id"].nunique()),
        "n_orders": int(orders_clean["order_id"].nunique()),
        "date_min": str(orders_clean["order_date"].min().date()),
        "date_max": str(orders_clean["order_date"].max().date()),
        "quality_flags": {c: int(orders_clean[c].sum()) for c in flag_cols},
        "segmentation": {
            "k": int(meta_seg["k"]),
            "silhouette": float(meta_seg["silhouette"]),
            "sse": float(meta_seg["sse"]),
            "n_dbscan_outliers": int(meta_seg["n_dbscan_outliers"]),
            "eval_k": eval_k.to_dict(orient="records"),
        },
        "churn_cv": churn_scores.to_dict(orient="records"),
        "churn_coherence": [] if churn_coherence is None else churn_coherence.to_dict(orient="records"),
        "churn_tree_rules": tree_rules,
        "next_purchase_eval": eval_next.to_dict(orient="records"),
        "top_concepts": orders_clean["product_concept_clean"].value_counts().head(20).to_dict(),
        "concept_availability": [] if concept_availability is None else concept_availability.to_dict(orient="records"),
    }


def export_ws5_results(
    output_dir: str | Path,
    orders_clean: pd.DataFrame,
    customer_table: pd.DataFrame,
    fp_rules: pd.DataFrame,
    df_pickup_points: pd.DataFrame,
    eval_k: pd.DataFrame,
    churn_scores: pd.DataFrame,
    eval_next: pd.DataFrame,
    meta_seg: dict,
    tree_rules: str,
    ws1_source: str = "dispo.parquet (WS1 export)",
    ws6_source: str = "regles_ws6 (WS6 export)",
    churn_coherence: pd.DataFrame | None = None,
    concept_availability: pd.DataFrame | None = None,
) -> Path:
    """Export WS5 parquet tables and metadata JSON to `Data/Cleaned data/` for Streamlit and Dagster."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    clients_out = customer_table.copy()
    for col in clients_out.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
        clients_out[col] = pd.to_datetime(clients_out[col])
    clients_out.to_parquet(out / "ws5_clients.parquet", index=False)

    _format_rules_for_export(fp_rules).to_parquet(out / "ws5_regles.parquet", index=False)
    df_pickup_points.to_parquet(out / "ws5_pickup_points.parquet", index=False)

    meta_json = _build_ws5_meta(
        orders_clean,
        eval_k,
        churn_scores,
        eval_next,
        meta_seg,
        tree_rules,
        ws1_source,
        ws6_source,
        churn_coherence,
        concept_availability,
    )
    (out / "ws5_meta.json").write_text(json.dumps(meta_json, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
