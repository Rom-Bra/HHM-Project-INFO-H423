"""Pickup order reconciliation, overall WS1 quality report, and downstream bridge."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .normalization import CORRECTIONS_CATEGORIES
from .reference import nettoyer_ref, problemes_ref
from .snapshots import SNAPSHOT_REQUIRED_COLS, nettoyer


def comparer_pickup(propre: pd.DataFrame, pickup: pd.DataFrame) -> pd.DataFrame:
    """Ventes des snapshots vs commandes pickup, par SKU × magasin × jour (= r3 du notebook).
    Le magasin du pickup vient du SKU dans les snapshots (le pickup n'a pas de magasin)."""
    pp = pickup.copy()
    pp["jour"] = pd.to_datetime(pp["order_date"], utc=True).dt.tz_localize(None).dt.normalize()
    sku_mag = propre.drop_duplicates("sku")[["sku", "shop_branch"]]
    pp = pp.drop(columns=["shop_branch"], errors="ignore").merge(sku_mag, on="sku", how="left")

    debut, fin = pp["jour"].min(), pp["jour"].max()
    s = propre[(propre["snapshot_date"] >= debut) & (propre["snapshot_date"] <= fin)]
    cles = ["sku", "shop_branch"]
    v = s.groupby(cles + ["snapshot_date"])["ventes"].sum()
    c = (
        pp.dropna(subset=cles)
        .groupby(cles + ["jour"])["quantity_ordered"]
        .sum()
        .rename_axis(index={"jour": "snapshot_date"})
    )
    m = pd.concat([v.rename("ventes"), c.rename("commandes")], axis=1).fillna(0)
    return m[(m["ventes"] > 0) | (m["commandes"] > 0)]


def chiffres_pickup(r3: pd.DataFrame) -> dict:
    """Indicateurs synthétiques de réconciliation entre snapshots et commandes pickup."""
    v = r3[(r3["ventes"] > 0) & (r3["commandes"] > 0)]
    ecart = int(r3["ventes"].sum() - r3["commandes"].sum())
    return {
        "part_unites_confirmees": round(float(1 - abs(ecart) / r3["ventes"].sum()), 4),
        "part_lignes_identiques": round(float((v["ventes"] == v["commandes"]).mean()), 4),
        "ecart_unites": ecart,
    }


def construire_qualite(
    brut: pd.DataFrame,
    propre: pd.DataFrame,
    calendrier: pd.DataFrame,
    r3: pd.DataFrame,
    ref_propre: pd.DataFrame | None = None,
) -> dict:
    """Construit le dictionnaire qualité exporté vers `qualite.json` pour le dashboard WS1."""
    avant = brut["category"].value_counts()
    apres = propre["category"].value_counts()
    effet = (
        pd.DataFrame({"avant": avant, "apres": apres})
        .dropna()
        .assign(diff=lambda t: t["apres"] - t["avant"])
        .sort_values("diff", ascending=False)
        .head(5)
    )
    problemes = [
        {"probleme": "Catégories mal orthographiées", "lignes": int(brut["category"].isin(CORRECTIONS_CATEGORIES.keys()).sum()), "traitement": "Corrigé"},
        {"probleme": "Ventes négatives (corrections de stock)", "lignes": int((propre["quantity_sold"] < 0).sum()), "traitement": "Signalé (ventes = 0)"},
        {"probleme": "Quantités incohérentes", "lignes": int(propre["flag_incoherent"].sum()), "traitement": "Signalé"},
        {"probleme": "Stock discontinu", "lignes": int(propre["flag_discontinu"].sum()), "traitement": "Signalé"},
        {"probleme": "Stocks extrêmes", "lignes": int(propre["flag_extreme"].sum()), "traitement": "Signalé"},
        {"probleme": "DLC dépassée (ventes réelles, date fausse)", "lignes": int(propre["flag_dlc_suspecte"].sum()), "traitement": "Signalé (hors douteux)"},
        {"probleme": "DDM dépassée de plus de 90 jours (date fausse)", "lignes": int(propre["flag_ddm_suspecte"].sum()), "traitement": "Signalé (hors douteux)"},
        {"probleme": "origin_quantity < stock de début", "lignes": int((propre["origin_quantity"] < propre["quantity_put_on_sale_start_of_day"]).sum()), "traitement": "Rapport"},
        {"probleme": "Jours sans aucune donnée", "lignes": int((~calendrier["donnees_presentes"]).sum()), "traitement": "Marqué (jours)"},
    ]
    if ref_propre is not None:
        problemes.extend(problemes_ref(ref_propre, propre))

    return {
        "lignes_snapshots": int(len(propre)),
        "validation_pickup": chiffres_pickup(r3),
        "problemes": problemes,
        "effet_categories": [
            {"categorie": c, "avant": int(r["avant"]), "apres": int(r["apres"])}
            for c, r in effet.iterrows()
        ],
    }


def load_ws1_downstream_inputs(
    cleaned_dir: str | Path,
    snapshots_path: str | Path | None = None,
    ref_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return `(dispo_categories, ref_propre, source_label)` from WS1 exports or WS1 functions."""
    cleaned = Path(cleaned_dir)
    dispo_path = cleaned / "dispo.parquet"
    ref_propre_path = cleaned / "ref_propre.parquet"

    if dispo_path.exists() and ref_propre_path.exists():
        dispo_cats = (
            pd.read_parquet(dispo_path, columns=["ean_code", "product_name", "category"])
            .assign(ean_code=lambda df_: df_["ean_code"].astype(str).str.strip())
            .drop_duplicates(subset=["ean_code"])
            .reset_index(drop=True)
        )
        ref_propre = pd.read_parquet(ref_propre_path)
        ref_propre["ean_code"] = ref_propre["ean_code"].astype(str).str.strip()
        return dispo_cats, ref_propre, "dispo.parquet + ref_propre.parquet (WS1 exports)"

    if snapshots_path is None or ref_path is None:
        raise FileNotFoundError(
            "WS1 exports (`dispo.parquet`, `ref_propre.parquet`) missing and raw paths not provided."
        )

    propre = nettoyer(pd.read_parquet(snapshots_path, columns=SNAPSHOT_REQUIRED_COLS))
    propre["ean_code"] = propre["ean_code"].astype(str).str.strip()
    dispo_cats = (
        propre[["ean_code", "product_name", "category"]]
        .drop_duplicates(subset=["ean_code"])
        .reset_index(drop=True)
    )
    ref_propre = nettoyer_ref(pd.read_parquet(ref_path), propre)
    return dispo_cats, ref_propre, "ws1_cleaning.nettoyer() + nettoyer_ref() (WS1)"
