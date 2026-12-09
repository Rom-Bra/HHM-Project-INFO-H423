"""Customer order cleaning consuming WS1 canonical categories and product reference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..ws1_cleaning import CORRECTIONS_CATEGORIES


def _normalize_local_date(
    series: pd.Series, tz: str = "Europe/Brussels", assume_utc: bool = False
) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    if getattr(dt.dt, "tz", None) is None and assume_utc:
        dt = dt.dt.tz_localize("UTC")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert(tz).dt.tz_localize(None)
    return dt.dt.normalize()


def clean_customer_orders(
    raw_orders: pd.DataFrame,
    raw_ref: pd.DataFrame,
    ws1_categories: pd.DataFrame | None = None,
    category_corrections: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Clean `customer_orders` using WS1 taxonomy and non-destructive order quality flags."""
    d = raw_orders.copy()
    d["ean_code"] = d["ean_code"].astype(str).str.strip()

    # Align UTC timestamps to local Brussels calendar day (matches WS1 convention)
    d["order_datetime_local"] = pd.to_datetime(d["order_datetime"], utc=True).dt.tz_convert(
        "Europe/Brussels"
    ).dt.tz_localize(None)
    d["order_date"] = d["order_datetime_local"].dt.normalize()
    d["pick_up_date"] = _normalize_local_date(d["pick_up_date"])
    d["expiry_date_norm"] = _normalize_local_date(d["expiry_date"])

    ref_cols = [
        c for c in ["ean_code", "product_concept", "main_category", "bio", "flag_ean_interne", "flag_bio_inconnu"]
        if c in raw_ref.columns
    ]
    ref = raw_ref[ref_cols].copy()
    ref["ean_code"] = ref["ean_code"].astype(str).str.strip()
    ref = ref.drop_duplicates(subset=["ean_code"])
    d = d.merge(ref, on="ean_code", how="left")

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
        d["flag_cat_diff"] = (
            d["ws1_category"].notna() & ref_cat.notna() & (d["ws1_category"] != ref_cat)
        )
        d = d.drop(columns=["ws1_category"])
    else:
        d["category"] = ref_cat.fillna("Unknown")
        d["flag_cat_diff"] = False

    d["product_concept_clean"] = d["product_concept"].fillna("unknown")
    d["bio_bool"] = d["bio"].map({True: True, False: False}).fillna(False)

    d["revenue_eur"] = d["quantity"] * d["new_price"]
    d["original_value_eur"] = d["quantity"] * d["old_price"]
    d["discount_pct"] = np.where(
        d["old_price"] > 0,
        ((d["old_price"] - d["new_price"]) / d["old_price"]).clip(lower=0.0, upper=1.0),
        0.0,
    )
    d["days_to_expiry"] = (d["expiry_date_norm"] - d["order_date"]).dt.days

    e = d["ean_code"]
    d["flag_invalid_ean"] = (
        e.map(lambda x: len(set(x)) <= 1)
        | ~e.str.len().isin([8, 12, 13, 14])
        | ~e.str.isdigit()
    )
    d["flag_nonpos_price"] = (d["new_price"] <= 0) | (d["old_price"] <= 0)
    d["flag_price_mismatch"] = d["new_price"] > d["old_price"]
    d["flag_expired_dlc"] = (d["date_type"] == "DLC") & (d["expiry_date_norm"] < d["order_date"])
    d["flag_unreferenced_ean"] = d["product_concept"].isna()
    d["flag_suspect"] = (
        d["flag_nonpos_price"]
        | d["flag_price_mismatch"]
        | d["flag_expired_dlc"]
        | d["flag_unreferenced_ean"]
        | d["flag_invalid_ean"]
    )
    return d
