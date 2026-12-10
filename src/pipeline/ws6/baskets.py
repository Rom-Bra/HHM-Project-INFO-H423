"""Line and basket preparation for Workstream 6 (consuming WS1 canonical labels and shared flags)."""

from __future__ import annotations

import pandas as pd

from ..ws1 import unifier
from ..ws1.orders import _add_order_quality_flags

NIVEAUX = ["produit", "concept", "categorie"]
SEUILS = {"produit": 30, "concept": 30, "categorie": 30}   # nb minimum de commandes contenant la paire
MIN_CLIENTS = 10                                           # nb minimum de clients différents
LIFT_FORT = 1.5                                            # règle forte : lift >= 1,5 ...
CONF_MIN = 0.10                                            # ... et confiance >= 10 %

_REQUIRED_WS1_FLAGS = {
    "flag_quantite_nulle",
    "flag_date_incoherente",
    "flag_ddm_suspecte",
    "flag_quantite_aberrante",
    "flag_suspect_ws6",
}


def preparer_lignes(clean_orders: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les 3 niveaux et les flags WS6 en réutilisant directement les colonnes WS1."""
    d = clean_orders.copy()
    # Niveau produit : le NOM normalisé, pas l'EAN. Un EAN a toujours un seul nom, mais un même produit
    # pesé (steak tartare, cabillaud…) a souvent plusieurs EAN (poids/prix codé dedans) : on les regroupe.
    # Les EAN invalides (vrac, codes internes) sont gardés : ils désignent bien un seul produit.
    d["produit"] = d["product_name_canon"] if "product_name_canon" in d.columns else unifier(d["product_name"])
    d["concept"] = (
        d["product_concept_canon"] if "product_concept_canon" in d.columns else unifier(d["product_concept_clean"])
    )
    d["categorie"] = d["category_canon"] if "category_canon" in d.columns else unifier(d["category"])

    if not _REQUIRED_WS1_FLAGS.issubset(d.columns):
        d = _add_order_quality_flags(d)
    d["flag_ddm_depassee"] = d["flag_ddm_suspecte"]
    return d


def construire_paniers(lignes: pd.DataFrame, exclure_suspects: bool = False) -> pd.DataFrame:
    """Lignes qui comptent comme un achat. Version prudente : sans lignes suspectes
    (DLC dépassée, DDM > 90 j, quantité aberrante, commande à date incohérente)."""
    p = lignes[~lignes["flag_quantite_nulle"]]
    if exclure_suspects:
        p = p[~p["flag_suspect_ws6"]]
    return p
