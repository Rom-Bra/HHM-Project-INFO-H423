"""Daily product snapshot cleaning, availability reconstruction (`dispo`), and calendar."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .normalization import CORRECTIONS_CATEGORIES, DDM_JOURS_MAX, SEUIL_EXTREME

SNAPSHOT_REQUIRED_COLS: list[str] = [
    "snapshot_date",
    "expiry_date",
    "category",
    "quantity_sold",
    "quantity_put_on_sale_start_of_day",
    "quantity_end_sales",
    "sku",
    "shop_branch",
    "date_type",
    "ean_code",
    "product_name",
]


def _add_snapshot_flags(d: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les flags qualité sur les snapshots sans supprimer de ligne."""
    debut = d["quantity_put_on_sale_start_of_day"]
    fin = d["quantity_end_sales"]

    # 4) Quantités incohérentes sur la ligne (S7)
    d["flag_incoherent"] = (debut - d["quantity_sold"]) != fin

    # 5) Stock qui ne suit pas la veille, même lot et même magasin (S8)
    d = d.sort_values(["sku", "shop_branch", "snapshot_date"])
    fin_veille = d.groupby(["sku", "shop_branch"])["quantity_end_sales"].shift(1)
    d["flag_discontinu"] = fin_veille.notna() & (d["quantity_put_on_sale_start_of_day"] != fin_veille)

    # 6) Stocks extrêmes (S9)
    seuil = d.groupby("category")["quantity_put_on_sale_start_of_day"].transform(
        lambda s: s.quantile(SEUIL_EXTREME)
    )
    d["flag_extreme"] = d["quantity_put_on_sale_start_of_day"] > seuil

    # 7) DLC dépassée (S10)
    d["flag_dlc_suspecte"] = (d["date_type"] == "DLC") & (d["expiry_date"] < d["snapshot_date"])

    # 8) DDM dépassée de plus de 90 jours (date probablement mal saisie)
    d["flag_ddm_suspecte"] = (d["date_type"] == "DDM") & (
        (d["snapshot_date"] - d["expiry_date"]).dt.days > DDM_JOURS_MAX
    )
    return d


def nettoyer(brut: pd.DataFrame) -> pd.DataFrame:
    """Nettoie les snapshots. Ne modifie jamais `brut` : renvoie une copie."""
    d = brut.copy()

    # 1) Dates : on ne garde que le jour (enlève les heures parasites 00:00 / 01:00)
    d["snapshot_date"] = pd.to_datetime(d["snapshot_date"]).dt.normalize()
    d["expiry_date"] = pd.to_datetime(d["expiry_date"]).dt.normalize()

    # 2) Catégories : une seule écriture par catégorie
    d["category"] = d["category"].replace(CORRECTIONS_CATEGORIES)

    # 3) Ventes négatives : séparées en ventes (>= 0) et retours
    d["ventes"] = d["quantity_sold"].clip(lower=0)
    d["retours"] = (-d["quantity_sold"]).clip(lower=0)

    # 4) à 8) Signalements : on garde les lignes, on ajoute une colonne Vrai/Faux
    return _add_snapshot_flags(d)


def construire_dispo(propre: pd.DataFrame) -> pd.DataFrame:
    """Une ligne = produit (EAN) × magasin × jour. Les lignes douteuses sont GARDÉES et marquées."""
    dispo = propre.groupby(["ean_code", "shop_branch", "snapshot_date"]).agg(
        product_name=("product_name", "first"),
        category=("category", "first"),
        nb_lots=("sku", "nunique"),
        stock_debut=("quantity_put_on_sale_start_of_day", "sum"),
        stock_fin=("quantity_end_sales", "sum"),
        ventes=("ventes", "sum"),
        retours=("retours", "sum"),
        donnee_douteuse=("flag_incoherent", "any"),     # S7
        stock_discontinu=("flag_discontinu", "any"),    # S8
        stock_extreme=("flag_extreme", "any"),          # S9
        dlc_suspecte=("flag_dlc_suspecte", "any"),      # S10
        ddm_suspecte=("flag_ddm_suspecte", "any"),      # S10 bis
    ).reset_index()
    dispo["vente_negative"] = dispo["retours"] > 0      # S6

    # douteux = le STOCK est moins fiable. DLC / DDM exclues : ventes réelles, seule la date est fausse.
    dispo["douteux"] = dispo[
        ["vente_negative", "donnee_douteuse", "stock_discontinu", "stock_extreme"]
    ].any(axis=1)

    dispo["statut"] = "en_vente"
    dispo.loc[(dispo["stock_debut"] > 0) & (dispo["stock_fin"] == 0), "statut"] = "epuise_dans_la_journee"
    dispo.loc[dispo["stock_debut"] == 0, "statut"] = "rupture"

    dispo["diagnostic"] = np.select(
        [
            dispo["statut"] == "rupture",
            dispo["statut"] == "epuise_dans_la_journee",
            dispo["ventes"] == 0,
        ],
        ["pas_de_stock", "stock_insuffisant", "demande_faible"],
        default="vente_normale",
    )
    return dispo


def construire_calendrier(propre: pd.DataFrame) -> pd.DataFrame:
    """Un jour par ligne, du premier au dernier snapshot. donnees_presentes = Faux si aucun snapshot."""
    cal = pd.DataFrame({"jour": pd.date_range(propre["snapshot_date"].min(), propre["snapshot_date"].max())})
    cal["nb_lignes"] = cal["jour"].map(propre.groupby("snapshot_date").size()).fillna(0).astype(int)
    cal["donnees_presentes"] = cal["nb_lignes"] > 0
    cal["dimanche"] = cal["jour"].dt.dayofweek == 6
    return cal
