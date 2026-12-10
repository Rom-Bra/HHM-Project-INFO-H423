"""Unified customer order cleaning with canonical labels and shared quality flags (WS1 -> WS5 & WS6)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .normalization import CORRECTIONS_CATEGORIES, DDM_JOURS_MAX, SEUIL_EXTREME, unifier


def _normalize_local_date(
    series: pd.Series, tz: str = "Europe/Brussels", assume_utc: bool = False
) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    if getattr(dt.dt, "tz", None) is None and assume_utc:
        dt = dt.dt.tz_localize("UTC")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert(tz).dt.tz_localize(None)
    return dt.dt.normalize()


def _parse_order_dates(d: pd.DataFrame) -> pd.DataFrame:
    d["order_datetime_local"] = pd.to_datetime(d["order_datetime"], utc=True).dt.tz_convert(
        "Europe/Brussels"
    ).dt.tz_localize(None)
    d["order_date"] = d["order_datetime_local"].dt.normalize()
    d["pick_up_date"] = _normalize_local_date(d["pick_up_date"])
    d["expiry_date_norm"] = _normalize_local_date(d["expiry_date"])
    return d


def _enrich_order_taxonomy(
    d: pd.DataFrame,
    raw_ref: pd.DataFrame,
    ws1_categories: pd.DataFrame | None,
    category_corrections: dict[str, str] | None,
) -> pd.DataFrame:
    ref_cols = [
        c
        for c in [
            "ean_code",
            "product_concept",
            "product_concept_canon",
            "main_category",
            "category_canon",
            "bio",
            "flag_ean_interne",
            "flag_bio_inconnu",
            "flag_unite_manquante",
            "flag_quantite_extreme",
        ]
        if c in raw_ref.columns
    ]
    ref = raw_ref[ref_cols].copy()
    ref["ean_code"] = ref["ean_code"].astype(str).str.strip()
    d = d.merge(ref.drop_duplicates(subset=["ean_code"]), on="ean_code", how="left")

    corr = CORRECTIONS_CATEGORIES if category_corrections is None else category_corrections
    ref_cat = d["main_category"].replace(corr)
    if ws1_categories is not None:
        ws1_map = (
            ws1_categories[["ean_code", "category"]]
            .assign(ean_code=lambda df_: df_["ean_code"].astype(str).str.strip())
            .rename(columns={"category": "ws1_category"})
            .drop_duplicates(subset=["ean_code"])
        )
        d = d.merge(ws1_map, on="ean_code", how="left")
        d["category"] = d["ws1_category"].fillna(ref_cat).fillna("Unknown")
        d["flag_cat_diff"] = d["ws1_category"].notna() & ref_cat.notna() & (d["ws1_category"] != ref_cat)
        d = d.drop(columns=["ws1_category"])
    else:
        d["category"] = ref_cat.fillna("Unknown")
        d["flag_cat_diff"] = False

    d["product_concept_clean"] = d["product_concept"].fillna("unknown")
    d["product_name_canon"] = unifier(d["product_name"])
    if "product_concept_canon" not in d.columns or d["product_concept_canon"].isna().all():
        d["product_concept_canon"] = unifier(d["product_concept_clean"])
    d["category_canon"] = unifier(d["category"])
    d["bio_bool"] = d["bio"].map({True: True, False: False}).fillna(False)
    return d


def _add_order_monetary_metrics(d: pd.DataFrame) -> pd.DataFrame:
    d["revenue_eur"] = d["quantity"] * d["new_price"]
    d["original_value_eur"] = d["quantity"] * d["old_price"]
    d["discount_pct"] = np.where(
        d["old_price"] > 0,
        ((d["old_price"] - d["new_price"]) / d["old_price"]).clip(lower=0.0, upper=1.0),
        0.0,
    )
    d["days_to_expiry"] = (d["expiry_date_norm"] - d["order_date"]).dt.days
    return d


def _add_order_quality_flags(d: pd.DataFrame) -> pd.DataFrame:
    e = d["ean_code"]
    d["flag_invalid_ean"] = (
        e.map(lambda x: len(set(x)) <= 1) | ~e.str.len().isin([8, 12, 13, 14]) | ~e.str.isdigit()
    )
    d["flag_nonpos_price"] = (d["new_price"] <= 0) | (d["old_price"] <= 0)
    d["flag_price_mismatch"] = d["new_price"] > d["old_price"]
    d["flag_expired_dlc"] = (d["date_type"] == "DLC") & (d["expiry_date_norm"] < d["order_date"])
    d["flag_ddm_suspecte"] = (d["date_type"] == "DDM") & (
        (d["order_date"] - d["expiry_date_norm"]).dt.days > DDM_JOURS_MAX
    )
    d["flag_date_incoherente"] = (d["pick_up_date"] < d["order_date"]).groupby(d["order_id"]).transform("any")
    d["flag_quantite_nulle"] = d["quantity"] <= 0
    seuil_q = d.groupby("category_canon")["quantity"].transform(lambda q: q.quantile(SEUIL_EXTREME))
    d["flag_quantite_aberrante"] = d["quantity"] > seuil_q
    d["flag_unreferenced_ean"] = d["product_concept"].isna()
    for ws1_flag in ["flag_ean_interne", "flag_bio_inconnu", "flag_unite_manquante", "flag_quantite_extreme"]:
        if ws1_flag in d.columns:
            d[ws1_flag] = d[ws1_flag].fillna(False).astype(bool)
    d["flag_suspect"] = (
        d["flag_nonpos_price"]
        | d["flag_price_mismatch"]
        | d["flag_expired_dlc"]
        | d["flag_unreferenced_ean"]
        | d["flag_invalid_ean"]
    )
    d["flag_suspect_ws6"] = (
        d["flag_expired_dlc"]
        | d["flag_ddm_suspecte"]
        | d["flag_quantite_aberrante"]
        | d["flag_date_incoherente"]
    )
    return d


def clean_customer_orders(
    raw_orders: pd.DataFrame,
    raw_ref: pd.DataFrame,
    ws1_categories: pd.DataFrame | None = None,
    category_corrections: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Clean `customer_orders` once in WS1 with canonical labels and shared quality flags for WS5 & WS6."""
    d = raw_orders.copy()
    d["ean_code"] = d["ean_code"].astype(str).str.strip()
    d = _parse_order_dates(d)
    d = _enrich_order_taxonomy(d, raw_ref, ws1_categories, category_corrections)
    d = _add_order_monetary_metrics(d)
    return _add_order_quality_flags(d)
