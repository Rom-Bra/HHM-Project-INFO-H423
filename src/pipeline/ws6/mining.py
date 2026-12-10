"""Pairwise association rule mining, scoring, and multi-level enrichment for Workstream 6."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .baskets import CONF_MIN, LIFT_FORT, MIN_CLIENTS, NIVEAUX, SEUILS


def _build_pair_counts(
    df: pd.DataFrame,
    niveau: str,
    min_paniers: int,
    min_clients: int,
) -> tuple[pd.DataFrame, np.ndarray, pd.Series, int]:
    """Count co-occurrences (`n_AB`) and distinct customers (`n_clients`) per undirected item pair."""
    n_tot = df["order_id"].nunique()
    b = df[["order_id", "user_id", niveau]].dropna().drop_duplicates(["order_id", niveau])
    n_item = b[niveau].value_counts()
    b = b[b[niveau].map(n_item) >= min_paniers]
    b = b[b.groupby("order_id")[niveau].transform("size") >= 2]

    codes, valeurs = pd.factorize(b[niveau])
    b_idx = pd.DataFrame({
        "order_id": b["order_id"].to_numpy(),
        "user_id": b["user_id"].to_numpy(),
        "x": codes.astype("int32"),
    })
    p = b_idx.merge(b_idx[["order_id", "x"]], on="order_id", suffixes=("_A", "_B"))
    p = p[p["x_A"] < p["x_B"]]
    paires = (
        p.groupby(["x_A", "x_B"])
        .agg(n_AB=("order_id", "size"), n_clients=("user_id", "nunique"))
        .reset_index()
    )
    paires = paires[(paires["n_AB"] >= min_paniers) & (paires["n_clients"] >= min_clients)]
    return paires, np.asarray(valeurs), n_item, n_tot


def calculer_regles(
    df: pd.DataFrame,
    niveau: str,
    min_paniers: int | None = None,
    min_clients: int = MIN_CLIENTS,
) -> pd.DataFrame:
    """Toutes les règles A -> B d'un niveau qui passent les seuils de commandes et de clients."""
    min_paniers = SEUILS[niveau] if min_paniers is None else min_paniers
    paires, valeurs, n_item, n_tot = _build_pair_counts(df, niveau, min_paniers, min_clients)
    inv = paires.rename(columns={"x_A": "x_B", "x_B": "x_A"})
    r = pd.concat([paires, inv], ignore_index=True)
    r["A"], r["B"] = valeurs[r["x_A"]], valeurs[r["x_B"]]
    r["n_A"], r["n_B"] = r["A"].map(n_item).to_numpy(), r["B"].map(n_item).to_numpy()
    r["support"] = r["n_AB"] / n_tot
    r["confiance"] = r["n_AB"] / r["n_A"]
    r["part_B"] = r["n_B"] / n_tot
    r["lift"] = r["confiance"] / r["part_B"]
    r["cosine"] = r["n_AB"] / np.sqrt(r["n_A"] * r["n_B"])
    r.insert(0, "niveau", niveau)
    cols = ["niveau", "A", "B", "n_A", "n_B", "n_AB", "n_clients", "support", "confiance", "part_B", "lift", "cosine"]
    return r[cols].sort_values("lift", ascending=False).reset_index(drop=True)


def est_forte(r: pd.DataFrame) -> pd.Series:
    """Mask of strong association rules (`lift >= LIFT_FORT` and `confiance >= CONF_MIN`)."""
    return (r["lift"] >= LIFT_FORT) & (r["confiance"] >= CONF_MIN)


def meilleures(r: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Les n meilleures règles fortes, classées par CONFIANCE puis nb de clients (pas par lift :
    les lifts énormes viennent de produits rares, disponibles quelques jours seulement)."""
    return r[est_forte(r)].sort_values(["confiance", "n_clients"], ascending=False).head(n)


def _enrich_product_rules(
    rules_prod: pd.DataFrame,
    concept_de: pd.Series,
    cat_produit: pd.Series,
    lift_concept: pd.Series,
) -> pd.DataFrame:
    e = rules_prod.copy()
    e["libelle_A"], e["libelle_B"] = e["A"], e["B"]
    e["concept_A"], e["concept_B"] = e["A"].map(concept_de), e["B"].map(concept_de)
    e["categorie_A"], e["categorie_B"] = e["A"].map(cat_produit), e["B"].map(cat_produit)
    e["lift_concept"] = [lift_concept.get((a, b), np.nan) for a, b in zip(e["concept_A"], e["concept_B"])]
    e["statut_concept"] = np.select(
        [e["concept_A"] == e["concept_B"], e["lift_concept"] >= LIFT_FORT, e["lift_concept"].notna()],
        ["variante (même concept)", "confirmée par le concept", "concept lié faiblement"],
        default="concept sous les seuils",
    )
    return e


def _enrich_concept_rules(rules_concept: pd.DataFrame, cat_concept: pd.Series) -> pd.DataFrame:
    c = rules_concept.copy()
    c["libelle_A"], c["libelle_B"] = c["A"], c["B"]
    c["concept_A"], c["concept_B"] = c["A"], c["B"]
    c["categorie_A"], c["categorie_B"] = c["A"].map(cat_concept), c["B"].map(cat_concept)
    return c


def _enrich_category_rules(rules_cat: pd.DataFrame) -> pd.DataFrame:
    g = rules_cat.copy()
    g["libelle_A"], g["libelle_B"] = g["A"], g["B"]
    g["categorie_A"], g["categorie_B"] = g["A"], g["B"]
    return g


def toutes_les_regles(paniers: pd.DataFrame) -> pd.DataFrame:
    """Règles des 3 niveaux en une table, avec noms lisibles, type (complément / variante) et statut concept."""
    R = {niv: calculer_regles(paniers, niv) for niv in NIVEAUX}

    mode = lambda s: s.mode().iat[0] if s.notna().any() else np.nan
    concept_de = paniers.dropna(subset=["produit"]).groupby("produit")["concept"].agg(mode)
    cat_produit = paniers.dropna(subset=["produit"]).groupby("produit")["categorie"].agg(mode)
    cat_concept = paniers.dropna(subset=["concept"]).groupby("concept")["categorie"].agg(mode)
    lift_concept = R["concept"].set_index(["A", "B"])["lift"]

    e = _enrich_product_rules(R["produit"], concept_de, cat_produit, lift_concept)
    c = _enrich_concept_rules(R["concept"], cat_concept)
    g = _enrich_category_rules(R["categorie"])

    out = pd.concat([e, c, g], ignore_index=True)
    out["forte"] = est_forte(out)
    out["type"] = np.where(
        out["categorie_A"] == out["categorie_B"], "même catégorie", "complément (autre catégorie)"
    )
    out.loc[out["niveau"] == "categorie", "type"] = "catégorie"
    out.loc[out["concept_A"].notna() & (out["concept_A"] == out["concept_B"]), "type"] = "variante (même concept)"
    out["A"], out["B"] = out["A"].astype(str), out["B"].astype(str)
    return out
