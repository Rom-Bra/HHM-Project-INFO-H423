"""Backward-compatibility facade for WS6 — logic lives under `baskets.py`, `mining.py`, and `validation.py`."""

from ..ws1 import DDM_JOURS_MAX, SEUIL_EXTREME, VALEURS_INCONNUES, _cle, unifier
from .baskets import (
    CONF_MIN,
    LIFT_FORT,
    MIN_CLIENTS,
    NIVEAUX,
    SEUILS,
    construire_paniers,
    preparer_lignes,
)
from .mining import (
    calculer_regles,
    est_forte,
    meilleures,
    toutes_les_regles,
)
from .validation import (
    comparer_niveaux,
    comparer_suspects,
    stabilite_temps,
)

__all__ = [
    "CONF_MIN",
    "DDM_JOURS_MAX",
    "LIFT_FORT",
    "MIN_CLIENTS",
    "NIVEAUX",
    "SEUIL_EXTREME",
    "SEUILS",
    "VALEURS_INCONNUES",
    "_cle",
    "calculer_regles",
    "comparer_niveaux",
    "comparer_suspects",
    "construire_paniers",
    "est_forte",
    "meilleures",
    "preparer_lignes",
    "stabilite_temps",
    "toutes_les_regles",
    "unifier",
]
