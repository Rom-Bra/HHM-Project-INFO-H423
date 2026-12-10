"""Customer-level RFM, purchase cadence, diversity, and moving-window feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_adaptive_churn_window(
    df_features: pd.DataFrame,
    min_days: int = 21,
    max_days: int = 90,
    k_std: float = 3.0,
    buffer_days: float = 7.0,
) -> pd.Series:
    """Compute a per-customer moving inactivity threshold (`avg_gap + 3*std + 7`, bounded `[21, 90]`)."""
    raw = df_features["avg_gap_days"] + k_std * df_features["std_gap_days"] + buffer_days
    return np.clip(np.round(raw), min_days, max_days).astype(int)


def _aggregate_core_metrics(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("user_id").agg(
        first_order=("order_date", "min"),
        last_order=("order_date", "max"),
        active_days=("order_date", "nunique"),
        n_orders=("order_id", "nunique"),
        n_lines=("ean_code", "size"),
        n_items=("quantity", "sum"),
        total_revenue_eur=("revenue_eur", "sum"),
        avg_discount=("discount_pct", "mean"),
        bio_share=("bio_bool", "mean"),
        dlc_share=("date_type", lambda s: (s == "DLC").mean()),
        n_distinct_categories=("category", "nunique"),
        n_distinct_concepts=("product_concept_clean", "nunique"),
        n_pickup_points=("pickup_point", "nunique"),
        n_source_branches=("shop_branch", "nunique"),
        suspect_line_share=("flag_suspect", "mean"),
        invalid_ean_share=("flag_invalid_ean", "mean"),
        regular_client=("regular_client", "last"),
    )


def _compute_gap_stats(baskets: pd.DataFrame) -> pd.DataFrame:
    unique_days = (
        baskets[["user_id", "order_date"]]
        .drop_duplicates()
        .sort_values(["user_id", "order_date"])
    )
    unique_days["gap"] = unique_days.groupby("user_id")["order_date"].diff().dt.days
    return unique_days.groupby("user_id")["gap"].agg(
        avg_gap_days="mean", std_gap_days="std", max_gap_days="max"
    )


def _compute_recent_momentum(baskets: pd.DataFrame, ref_date: pd.Timestamp) -> pd.DataFrame:
    win_30 = ref_date - pd.Timedelta(days=29)
    win_60 = ref_date - pd.Timedelta(days=59)

    b_30 = baskets[baskets["order_date"] >= win_30].groupby("user_id").agg(
        orders_30d=("order_id", "nunique"), revenue_30d=("basket_revenue", "sum")
    )
    b_prev30 = (
        baskets[(baskets["order_date"] >= win_60) & (baskets["order_date"] < win_30)]
        .groupby("user_id")
        .agg(orders_prev_30d=("order_id", "nunique"))
    )
    return b_30.join(b_prev30, how="outer")


def _compute_pickup_loyalty(baskets: pd.DataFrame, n_orders: pd.Series) -> pd.DataFrame:
    pp_counts = baskets.groupby(["user_id", "pickup_point"])["order_id"].nunique().reset_index()
    pp_top = (
        pp_counts.sort_values(["user_id", "order_id"], ascending=[True, False])
        .drop_duplicates("user_id")
        .set_index("user_id")
    )
    return pd.DataFrame({
        "main_pickup_point": pp_top["pickup_point"],
        "main_pp_share": pp_top["order_id"] / n_orders,
    })


def _add_derived_ratios(customers: pd.DataFrame, ref_date: pd.Timestamp) -> pd.DataFrame:
    customers[["orders_30d", "revenue_30d", "orders_prev_30d"]] = (
        customers[["orders_30d", "revenue_30d", "orders_prev_30d"]].fillna(0.0)
    )
    customers["freq_ratio_30d"] = (customers["orders_30d"] + 0.5) / (customers["orders_prev_30d"] + 0.5)
    customers["recency_days"] = (ref_date - customers["last_order"]).dt.days
    customers["tenure_days"] = (ref_date - customers["first_order"]).dt.days + 1
    customers["avg_basket_eur"] = customers["total_revenue_eur"] / customers["n_orders"]
    customers["items_per_order"] = customers["n_items"] / customers["n_orders"]

    default_gap = customers["avg_gap_days"].median()
    customers["avg_gap_days"] = customers["avg_gap_days"].fillna(default_gap if pd.notna(default_gap) else 7.0)
    customers["std_gap_days"] = customers["std_gap_days"].fillna(0.0)
    customers["max_gap_days"] = customers["max_gap_days"].fillna(customers["avg_gap_days"])
    customers["recency_gap_ratio"] = customers["recency_days"] / (customers["avg_gap_days"] + 1.0)
    customers["churn_window_days"] = compute_adaptive_churn_window(customers)
    return customers


def build_customer_features(
    orders_clean: pd.DataFrame,
    ref_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Aggregate cleaned order lines into user-level RFM, regularity, diversity, and quality features."""
    ref_date = orders_clean["order_date"].max() if ref_date is None else pd.Timestamp(ref_date).normalize()
    df = orders_clean[orders_clean["order_date"] <= ref_date].copy()
    if df.empty:
        return pd.DataFrame()

    baskets = (
        df.groupby(["user_id", "order_id", "order_date", "pickup_point"], as_index=False)
        .agg(basket_revenue=("revenue_eur", "sum"))
        .sort_values(["user_id", "order_date", "order_id"])
    )
    cat_probs = pd.crosstab(df["user_id"], df["category"], normalize="index")
    entropies = -(cat_probs * np.log2(cat_probs.where(cat_probs > 0))).sum(axis=1).rename("category_entropy")
    top_cat_shares = (
        df.assign(is_fv=df["category"] == "Fruits & légumes", is_dairy=df["category"] == "Crèmerie")
        .groupby("user_id")[["is_fv", "is_dairy"]]
        .mean()
        .rename(columns={"is_fv": "fruits_veg_share", "is_dairy": "dairy_share"})
    )

    customers = _aggregate_core_metrics(df)
    customers = (
        customers
        .join(entropies)
        .join(_compute_gap_stats(baskets))
        .join(_compute_recent_momentum(baskets, ref_date))
        .join(_compute_pickup_loyalty(baskets, customers["n_orders"]))
        .join(top_cat_shares)
    )
    return _add_derived_ratios(customers, ref_date).reset_index()
