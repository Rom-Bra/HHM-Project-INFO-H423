"""Shared canonical label normalization and category spelling validation (WS1 -> WS5 & WS6)."""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

# Variantes d'orthographe trouvées dans les données -> une seule écriture
CORRECTIONS_CATEGORIES: dict[str, str] = {
    "Viandes/ poissons & végés": "Viandes poissons & végés",
    "Viandes, poissons & végés": "Viandes poissons & végés",
    "Apéritif": "Apéritifs",
    "Fruits et légumes": "Fruits & légumes",
    "Fruits & Légumes": "Fruits & légumes",
}

SEUIL_EXTREME = 0.999   # flag_extreme : les 0,1 % de stocks / quantités les plus hauts
DDM_JOURS_MAX = 90      # flag_ddm_suspecte : DDM dépassée de plus de 90 jours
VALEURS_INCONNUES = {"unknown", "Unknown", ""}


def _cle(t: str) -> str:
    """Clé de comparaison : minuscules, sans accents, 'et' = '&', sans ponctuation, sans s/x final."""
    t = unicodedata.normalize("NFKD", str(t).lower()).encode("ascii", "ignore").decode()
    t = re.sub(r"\bet\b", "&", t)
    return " ".join(re.sub(r"(s|x)$", "", m) for m in re.sub(r"[^a-z0-9&]+", " ", t).split())


def unifier(s: pd.Series) -> pd.Series:
    """Remplace chaque valeur par l'écriture la plus fréquente parmi celles qui ont la même clé."""
    s = s.astype("object")
    s = s.where(s.notna() & ~s.astype(str).str.strip().isin(VALEURS_INCONNUES)).str.strip()
    cles = {v: _cle(v) for v in s.dropna().unique()}
    k = s.map(cles)
    comptes = s.value_counts()
    plus_frequente = (
        pd.DataFrame({"v": comptes.index, "n": comptes.to_numpy()})
        .assign(k=lambda t: t["v"].map(cles))
        .sort_values("n", ascending=False)
        .drop_duplicates("k")
        .set_index("k")["v"]
    )
    return k.map(plus_frequente)


def variantes_de_categorie(propre: pd.DataFrame) -> dict:
    """Catégories qui ne diffèrent que par la casse, la ponctuation ou les espaces
    (ex. 'Fruits & Légumes' / 'Fruits & légumes') : une nouvelle variante à ajouter dans CORRECTIONS_CATEGORIES."""
    noms = pd.Series(propre["category"].dropna().unique())
    cle = (
        noms.str.lower()
        .str.replace(r"\bet\b", "&", regex=True)
        .str.replace(r"[^\w&]", "", regex=True)
    )
    groupes = noms.groupby(cle).agg(list)
    return {k: v for k, v in groupes.items() if len(v) > 1}
