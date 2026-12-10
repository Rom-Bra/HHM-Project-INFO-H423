"""Product reference (`product_reference`) cleaning, canonical labels, and quality checks."""

from __future__ import annotations

import pandas as pd

from .normalization import CORRECTIONS_CATEGORIES, unifier

QUANTITE_REF_MAX: dict[str, int] = {
    "kg": 50,
    "l": 50,
    "g": 50_000,
    "ml": 50_000,
    "cl": 5_000,
    "piece": 1_000,
}
QUANTITE_REF_MAX_DEFAUT = 50


def nettoyer_ref(ref: pd.DataFrame, propre: pd.DataFrame) -> pd.DataFrame:
    """product_reference nettoyée, une ligne par EAN. Rien n'est supprimé ni vidé :
    on complète la catégorie quand c'est possible et on signale le reste.
    Les flags restent ICI (pas dans dispo) : ils décrivent le produit, pas sa disponibilité."""
    r = ref.copy()
    r["ean_code"] = r["ean_code"].astype(str).str.strip()

    # main_category vide -> catégorie des snapshots (complète et déjà corrigée par nettoyer())
    cat_snap = (
        propre.assign(ean_code=propre["ean_code"].astype(str).str.strip())
        .drop_duplicates("ean_code")
        .set_index("ean_code")["category"]
    )
    r["categorie_completee"] = r["main_category"].isna() & r["ean_code"].isin(cat_snap.index)
    r["main_category"] = r["main_category"].fillna(r["ean_code"].map(cat_snap))
    r["main_category"] = r["main_category"].replace(CORRECTIONS_CATEGORIES)

    # Libellés canoniques partagés pour les workstreams aval (WS5, WS6)
    r["category_canon"] = unifier(r["main_category"])
    r["product_concept_canon"] = unifier(r["product_concept"])

    # unit / unit_quantity vides : laissés vides (on ne peut pas inventer un poids)
    r["flag_unite_manquante"] = r["unit"].isna() | r["unit_quantity"].isna()

    # Quantités absurdes (ex. 4 474 kg) : valeur GARDÉE telle quelle, seulement signalée
    seuil = r["unit"].map(QUANTITE_REF_MAX).fillna(QUANTITE_REF_MAX_DEFAUT)
    r["flag_quantite_extreme"] = r["unit_quantity"] > seuil

    # bio vide : laissé vide (vide ≠ « pas bio »)
    r["flag_bio_inconnu"] = r["bio"].isna()

    # EAN « bizarres » (ni 8 ni 13 chiffres = codes internes) : gardés
    r["flag_ean_interne"] = ~r["ean_code"].str.fullmatch(r"\d{8}|\d{13}")
    return r


def problemes_ref(ref_propre: pd.DataFrame, propre: pd.DataFrame) -> list[dict]:
    """Lignes de l'onglet Qualité pour product_reference : nb d'EAN concernés et leur part des ventes."""
    ventes = propre.assign(ean_code=propre["ean_code"].astype(str)).groupby("ean_code")["ventes"].sum()

    def ligne(nom: str, masque: pd.Series, traitement: str) -> dict:
        eans = ref_propre.loc[masque, "ean_code"]
        part = ventes.reindex(eans).sum() / ventes.sum() if ventes.sum() else 0
        return {
            "probleme": f"Réf. produit : {nom}",
            "lignes": int(masque.sum()),
            "traitement": f"{traitement} ({part:.1%} des ventes)",
        }

    return [
        ligne("catégorie vide (EAN)", ref_propre["categorie_completee"], "Complété avec les snapshots"),
        ligne("unité ou quantité vide (EAN)", ref_propre["flag_unite_manquante"], "Laissé vide + signalé"),
        ligne("quantité absurde (EAN)", ref_propre["flag_quantite_extreme"], "Gardé + signalé"),
        ligne("bio vide (EAN)", ref_propre["flag_bio_inconnu"], "Laissé vide + signalé"),
        ligne("EAN interne (EAN)", ref_propre["flag_ean_interne"], "Gardé + signalé"),
    ]
