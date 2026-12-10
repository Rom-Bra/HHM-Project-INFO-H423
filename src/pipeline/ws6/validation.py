"""Validation of WS6 association rules: taxonomy comparison, suspect sensitivity, and temporal stability."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .baskets import MIN_CLIENTS, NIVEAUX, SEUILS, construire_paniers
from .mining import calculer_regles, est_forte, meilleures


def _count_covered_orders(paniers: pd.DataFrame, fortes: pd.DataFrame, niveau: str) -> int:
    if fortes.empty:
        return 0
    b = paniers[["order_id", niveau]].dropna().drop_duplicates()
    items = set(fortes["A"].astype(str)) | set(fortes["B"].astype(str))
    bb = b[b[niveau].astype(str).isin(items)].assign(**{niveau: lambda x: x[niveau].astype(str)})
    pairs = bb.merge(bb, on="order_id").merge(
        fortes[["A", "B"]].astype(str),
        left_on=[f"{niveau}_x", f"{niveau}_y"],
        right_on=["A", "B"],
    )
    return int(pairs["order_id"].nunique())


def comparer_niveaux(paniers: pd.DataFrame, regles: pd.DataFrame) -> pd.DataFrame:
    """Un résumé par niveau : nb de règles, règles fortes, % de commandes couvertes, médianes du top 20."""
    n = paniers["order_id"].nunique()
    lignes = []
    for niv in NIVEAUX:
        r = regles[regles["niveau"] == niv]
        fortes = r[r["forte"]]
        top = meilleures(r)
        b = paniers[["order_id", niv]].dropna().drop_duplicates()
        couvertes = _count_covered_orders(paniers, fortes, niv)
        lignes.append({
            "niveau": niv,
            "elements": int(b[niv].nunique()),
            "pct_commandes_2_elements": float((b.groupby("order_id").size() >= 2).mean() * 100),
            "regles": int(len(r)),
            "regles_fortes": int(len(fortes)),
            "pct_commandes_avec_paire_forte": couvertes / n * 100 if n else 0.0,
            "lift_median_top20": float(top["lift"].median()) if len(top) else np.nan,
            "confiance_mediane_top20": float(top["confiance"].median() * 100) if len(top) else np.nan,
            "clients_medians_top20": float(top["n_clients"].median()) if len(top) else np.nan,
        })
    return pd.DataFrame(lignes)


def comparer_suspects(lignes: pd.DataFrame) -> pd.DataFrame:
    """Règles fortes calculées avec et sans lignes suspectes, mêmes critères."""
    p_avec, p_sans = construire_paniers(lignes, False), construire_paniers(lignes, True)
    res = []
    for niv in NIVEAUX:
        fa = calculer_regles(p_avec, niv)
        fs = calculer_regles(p_sans, niv)
        fa, fs = fa[est_forte(fa)], fs[est_forte(fs)]
        ka, ks = set(zip(fa["A"], fa["B"])), set(zip(fs["A"], fs["B"]))
        ta = set(zip(*meilleures(fa)[["A", "B"]].T.values)) if len(fa) else set()
        ts = set(zip(*meilleures(fs)[["A", "B"]].T.values)) if len(fs) else set()
        res.append({
            "niveau": niv,
            "fortes_avec_suspects": len(ka),
            "fortes_sans_suspects": len(ks),
            "communes": len(ka & ks),
            "disparues": len(ka - ks),
            "apparues": len(ks - ka),
            "pct_top20_commun": len(ta & ts) / max(1, len(ta)) * 100,
            "lignes_retirees": int(len(p_avec) - len(p_sans)),
            "commandes_retirees": int(p_avec["order_id"].nunique() - p_sans["order_id"].nunique()),
        })
    return pd.DataFrame(res)


def stabilite_temps(paniers: pd.DataFrame, niveau: str = "concept", top: int = 30) -> pd.DataFrame:
    """Meilleures règles (par confiance) de la 1re moitié de la période, revues dans la 2e (seuils divisés par 2)."""
    coupure = paniers["order_date"].median()
    kw = dict(min_paniers=SEUILS[niveau] // 2, min_clients=MIN_CLIENTS // 2)
    r1 = calculer_regles(paniers[paniers["order_date"] < coupure], niveau, **kw)
    r2 = calculer_regles(paniers[paniers["order_date"] >= coupure], niveau, **kw)
    t1 = meilleures(r1, top)
    s = t1.merge(r2, on=["A", "B"], how="left", suffixes=("_p1", "_p2"))
    s["stable"] = s["lift_p2"] > 1
    s["coupure"] = coupure
    return s[["A", "B", "lift_p1", "lift_p2", "confiance_p1", "confiance_p2", "stable", "coupure"]]
