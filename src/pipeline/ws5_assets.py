"""Dagster assets and checks for Workstream 5 (Customer Behaviour).

Lineage:
    [WS1: dispo, ref_propre] + raw_customer_orders -> clean_orders
      -> customer_features -> customer_segments -> churn_* / fpgrowth_rules (segment -> concept)
    clean_orders + [WS6: regles_ws6] + [WS1: dispo] -> next_purchase_predictions
    clean_orders + [WS1: commandes_pickup] + customer_segments -> pickup_points_summary
      -> ws5_exports (writes Data/Cleaned data/ws5_*.parquet + ws5_meta.json)
"""

from dataclasses import dataclass

import dagster as dg
from dagster import AssetExecutionContext
import pandas as pd

from src.pipeline.paths import CUSTOMER_ORDERS_FILENAME, ROOT, resolve_raw_dir
from src.pipeline.ws5 import (
    ChurnBenchmarkResult,
    NextPurchaseEvalResult,
    SegmentationResult,
    analyze_pickup_points,
    backtest_churn_coherence,
    build_customer_features,
    build_marketing_table,
    build_transaction_baskets,
    clean_customer_orders,
    compute_concept_availability,
    evaluate_kmeans_k,
    evaluate_next_purchase,
    export_ws5_results,
    extract_fpgrowth_rules,
    predict_current_next_purchases,
    prepare_churn_dataset,
    score_churn_risk,
    segment_customers,
    train_and_evaluate_churn,
)

RAW_DIR = resolve_raw_dir(ROOT)
CLEANED_DIR = ROOT / "Data" / "Cleaned data"
CUSTOMER_ORDERS_FILE = RAW_DIR / CUSTOMER_ORDERS_FILENAME

GROUP_WS5 = "workstream5"


@dataclass
class SegmentationArtifact:
    eval_k: pd.DataFrame
    result: SegmentationResult


def _md_table(df: pd.DataFrame) -> dg.MetadataValue:
    return dg.MetadataValue.md("```\n" + df.to_string() + "\n```")


@dg.asset(group_name=GROUP_WS5, description="Raw 1,000-customer basket lines (`customer_orders`).")
def raw_customer_orders(context: AssetExecutionContext) -> pd.DataFrame:
    df = pd.read_parquet(CUSTOMER_ORDERS_FILE)
    context.add_output_metadata({
        "rows": len(df),
        "customers": int(df["user_id"].nunique()),
        "file": str(CUSTOMER_ORDERS_FILE),
    })
    return df


@dg.asset(
    group_name=GROUP_WS5,
    description="Cleaned `customer_orders` consuming WS1 `dispo` categories and `ref_propre` directly.",
)
def clean_orders(
    context: AssetExecutionContext,
    raw_customer_orders: pd.DataFrame,
    ref_propre: pd.DataFrame,
    dispo: pd.DataFrame,
) -> pd.DataFrame:
    ws1_cats = dispo[["ean_code", "product_name", "category"]].drop_duplicates("ean_code")
    df = clean_customer_orders(raw_customer_orders, ref_propre, ws1_categories=ws1_cats)
    flag_cols = [c for c in df.columns if c.startswith("flag_")]
    context.add_output_metadata({
        "rows": len(df),
        "date_range": f"{df['order_date'].min().date()} -> {df['order_date'].max().date()}",
        "flags": dg.MetadataValue.json({c: int(df[c].sum()) for c in flag_cols}),
    })
    return df


@dg.asset(group_name=GROUP_WS5, description="User-level RFM, cadence, entropy, and moving churn window.")
def customer_features(context: AssetExecutionContext, clean_orders: pd.DataFrame) -> pd.DataFrame:
    feats = build_customer_features(clean_orders)
    context.add_output_metadata({
        "customers": len(feats),
        "median_churn_window_days": float(feats["churn_window_days"].median()),
    })
    return feats


@dg.asset(group_name=GROUP_WS5, description="K-Means (k=4) customer segmentation + DBSCAN outlier detection.")
def customer_segments(
    context: AssetExecutionContext, customer_features: pd.DataFrame
) -> SegmentationArtifact:
    eval_k = evaluate_kmeans_k(customer_features, k_range=range(2, 9))
    seg_res = segment_customers(customer_features, k=4)
    context.add_output_metadata({
        "silhouette": round(seg_res.metadata["silhouette"], 4),
        "dbscan_outliers": seg_res.metadata["n_dbscan_outliers"],
        "profiles": _md_table(seg_res.profiles[["segment", "n_customers", "revenue_med", "orders_med"]].round(2)),
    })
    return SegmentationArtifact(eval_k=eval_k, result=seg_res)


@dg.asset(
    group_name=GROUP_WS5,
    description="Rolling past-cutoff backtest comparing Fixed 60d vs. Moving (21-90d) churn windows.",
)
def churn_coherence_backtest(context: AssetExecutionContext, clean_orders: pd.DataFrame) -> pd.DataFrame:
    coherence_df = backtest_churn_coherence(clean_orders)
    context.add_output_metadata({
        "coherence": _md_table(
            coherence_df[["cutoff_date", "mode", "split", "f1", "false_inactive_rate"]].round(4)
        )
    })
    return coherence_df


@dg.asset(
    group_name=GROUP_WS5,
    description="Stratified 5-fold CV churn classifier benchmark on uncensored moving window (cutoff -90d).",
)
def churn_model(context: AssetExecutionContext, clean_orders: pd.DataFrame) -> ChurnBenchmarkResult:
    cutoff = clean_orders["order_date"].max() - pd.Timedelta(days=90)
    ds = prepare_churn_dataset(clean_orders, cutoff_date=cutoff, mode="adaptive", min_days=21, max_days=90)
    res = train_and_evaluate_churn(ds.X, ds.y)
    context.add_output_metadata({"cv_scores": _md_table(res.scores.round(4))})
    return res


@dg.asset(group_name=GROUP_WS5, description="Current customer churn probabilities & adaptive activity status.")
def churn_scores(
    context: AssetExecutionContext, churn_model: ChurnBenchmarkResult, clean_orders: pd.DataFrame
) -> pd.DataFrame:
    scored = score_churn_risk(churn_model.best_model, clean_orders, mode="adaptive")
    context.add_output_metadata({
        "status_counts": dg.MetadataValue.json(scored["activity_status"].value_counts().to_dict())
    })
    return scored


@dg.asset(group_name=GROUP_WS5, description="Segment-enriched FP-Growth rules (SEG::<segment> -> concept) aligned with WS6.")
def fpgrowth_rules(
    context: AssetExecutionContext, clean_orders: pd.DataFrame, customer_segments: SegmentationArtifact
) -> pd.DataFrame:
    seg_map = customer_segments.result.customers.set_index("user_id")["segment"]
    df_bool, _ = build_transaction_baskets(
        clean_orders, level="product_concept_clean", top_n=200, segment_map=seg_map, normalize_items=True
    )
    _, rules = extract_fpgrowth_rules(
        df_bool, min_support=0.008, min_confidence=0.10, min_lift=1.2, max_len=2, require_segment_antecedent=True
    )
    context.add_output_metadata({"n_segment_rules": len(rules)})
    return rules


@dg.asset(group_name=GROUP_WS5, description="30-day temporal holdout benchmark for next-purchase models.")
def next_purchase_benchmark(
    context: AssetExecutionContext, clean_orders: pd.DataFrame
) -> NextPurchaseEvalResult:
    res = evaluate_next_purchase(clean_orders, horizon_days=30, top_n_items=200, k=5)
    context.add_output_metadata({"holdout_eval": _md_table(res.metrics.round(4))})
    return res


@dg.asset(group_name=GROUP_WS5, description="Final top-5 next-purchase & cross-sell recommendations enriched with WS6 rules & WS1 stock.")
def next_purchase_predictions(
    context: AssetExecutionContext,
    clean_orders: pd.DataFrame,
    regles_ws6: pd.DataFrame,
    dispo: pd.DataFrame,
) -> pd.DataFrame:
    preds = predict_current_next_purchases(
        clean_orders, horizon_days=30, top_n_items=200, k=5, regles_ws6=regles_ws6, dispo=dispo
    )
    alerts = int(preds["hybrid_stock_alert"].sum()) if "hybrid_stock_alert" in preds.columns else 0
    context.add_output_metadata({"customers": len(preds), "stock_alerts": alerts})
    return preds


@dg.asset(
    group_name=GROUP_WS5,
    description="Pickup-point coverage reconciling `customer_orders` vs. WS1 `commandes_pickup`.",
)
def pickup_points_summary(
    context: AssetExecutionContext,
    clean_orders: pd.DataFrame,
    commandes_pickup: pd.DataFrame,
    customer_segments: SegmentationArtifact,
) -> pd.DataFrame:
    df_pp = analyze_pickup_points(clean_orders, commandes_pickup, customer_segments.result.customers)
    context.add_output_metadata({
        "pickup_points": len(df_pp),
        "sample_revenue_eur": round(float(df_pp["sample_revenue"].sum()), 2),
        "global_period_revenue_eur": round(float(df_pp["global_revenue_period"].sum()), 2),
    })
    return df_pp


@dg.asset(
    group_name=GROUP_WS5,
    description="Writes WS5 parquet outputs and `ws5_meta.json` into `Data/Cleaned data/`.",
)
def ws5_exports(
    context: AssetExecutionContext,
    clean_orders: pd.DataFrame,
    dispo: pd.DataFrame,
    customer_segments: SegmentationArtifact,
    churn_coherence_backtest: pd.DataFrame,
    churn_model: ChurnBenchmarkResult,
    churn_scores: pd.DataFrame,
    fpgrowth_rules: pd.DataFrame,
    next_purchase_benchmark: NextPurchaseEvalResult,
    next_purchase_predictions: pd.DataFrame,
    pickup_points_summary: pd.DataFrame,
) -> str:
    marketing_table = build_marketing_table(
        customer_segments.result.customers, churn_scores, next_purchase_predictions
    )
    avail_df = compute_concept_availability(clean_orders, dispo)
    out = export_ws5_results(
        CLEANED_DIR,
        clean_orders,
        marketing_table,
        fpgrowth_rules,
        pickup_points_summary,
        customer_segments.eval_k,
        churn_model.scores,
        next_purchase_benchmark.metrics,
        customer_segments.result.metadata,
        churn_model.tree_rules,
        ws1_source="dispo.parquet + ref_propre.parquet (Dagster WS1)",
        ws6_source="regles_ws6 (Dagster WS6)",
        churn_coherence=churn_coherence_backtest,
        concept_availability=avail_df,
    )
    context.add_output_metadata({"output_dir": str(out), "rows_exported": len(marketing_table)})
    return str(out)


@dg.asset_check(asset=churn_scores, description="Moving churn windows lie in [21, 90] and probabilities in [0, 1].")
def ws5_churn_bounds_valid(churn_scores: pd.DataFrame) -> dg.AssetCheckResult:
    bad_win = int(((churn_scores["churn_window_days"] < 21) | (churn_scores["churn_window_days"] > 90)).sum())
    bad_prob = int(((churn_scores["churn_prob"] < 0) | (churn_scores["churn_prob"] > 1) | churn_scores["churn_prob"].isna()).sum())
    return dg.AssetCheckResult(
        passed=(bad_win + bad_prob) == 0,
        metadata={"bad_windows": bad_win, "bad_probs": bad_prob, "customers": len(churn_scores)},
    )


@dg.asset_check(asset=pickup_points_summary, description="Sample revenue per hub does not exceed global app revenue.")
def ws5_pickup_coverage_consistent(pickup_points_summary: pd.DataFrame) -> dg.AssetCheckResult:
    over = int((pickup_points_summary["sample_revenue"] > pickup_points_summary["global_revenue_period"] + 1e-6).sum())
    return dg.AssetCheckResult(
        passed=over == 0,
        metadata={"hubs_over_100pct": over, "hubs": len(pickup_points_summary)},
    )


WS5_ASSETS = [
    raw_customer_orders,
    clean_orders,
    customer_features,
    customer_segments,
    churn_coherence_backtest,
    churn_model,
    churn_scores,
    fpgrowth_rules,
    next_purchase_benchmark,
    next_purchase_predictions,
    pickup_points_summary,
    ws5_exports,
]

WS5_CHECKS = [
    ws5_churn_bounds_valid,
    ws5_pickup_coverage_consistent,
]
