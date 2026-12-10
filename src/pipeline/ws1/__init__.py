"""Workstream 1 package exposing normalization, snapshot availability, product reference, order cleaning, and validation."""

from .normalization import (
    CORRECTIONS_CATEGORIES,
    DDM_JOURS_MAX,
    SEUIL_EXTREME,
    VALEURS_INCONNUES,
    _cle,
    unifier,
    variantes_de_categorie,
)
from .orders import clean_customer_orders
from .reference import (
    QUANTITE_REF_MAX,
    QUANTITE_REF_MAX_DEFAUT,
    nettoyer_ref,
    problemes_ref,
)
from .snapshots import (
    SNAPSHOT_REQUIRED_COLS,
    construire_calendrier,
    construire_dispo,
    nettoyer,
)
from .validation import (
    chiffres_pickup,
    comparer_pickup,
    construire_qualite,
    load_ws1_downstream_inputs,
)

__all__ = [
    "CORRECTIONS_CATEGORIES",
    "DDM_JOURS_MAX",
    "QUANTITE_REF_MAX",
    "QUANTITE_REF_MAX_DEFAUT",
    "SEUIL_EXTREME",
    "SNAPSHOT_REQUIRED_COLS",
    "VALEURS_INCONNUES",
    "_cle",
    "chiffres_pickup",
    "clean_customer_orders",
    "comparer_pickup",
    "construire_calendrier",
    "construire_dispo",
    "construire_qualite",
    "load_ws1_downstream_inputs",
    "nettoyer",
    "nettoyer_ref",
    "problemes_ref",
    "unifier",
    "variantes_de_categorie",
]
