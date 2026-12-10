"""Workstream 6 : produits achetés ensemble (règles d'association par paires, à 3 niveaux de taxonomie).

Mêmes règles que le notebook `Workstream6-Produits_achetes_ensemble.ipynb`.
Entrée : `clean_orders` du WS5 (commandes déjà jointes à `ref_propre` et aux catégories WS1).

    preparer_lignes(clean_orders)              -> lignes  (colonnes produit / concept / categorie + flags WS6)
    construire_paniers(lignes, exclure)        -> paniers (lignes qui comptent comme achat)
    calculer_regles(paniers, niveau)           -> règles A -> B d'un niveau (support, confiance, lift, cosine)
    toutes_les_regles(paniers)                 -> règles des 3 niveaux, enrichies (noms, complément, statut concept)
    comparer_niveaux(paniers, regles)          -> tableau « à quel niveau les règles sont-elles les plus nettes ? »
    comparer_suspects(lignes)                  -> règles fortes avec / sans lignes suspectes
"""

from __future__ import annotations

import difflib
import re
import unicodedata

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ paramètres (choix empiriques)
NIVEAUX = ["produit", "concept", "categorie"]
SEUILS = {"produit": 30, "concept": 30, "categorie": 30}   # nb minimum de commandes contenant la paire
MIN_CLIENTS = 10                                           # nb minimum de clients différents
LIFT_FORT = 1.5                                            # règle forte : lift >= 1,5 ...
CONF_MIN = 0.10                                            # ... et confiance >= 10 %
VALEURS_INCONNUES = {"unknown", "Unknown", ""}             # valeurs « bouche-trou » de clean_orders
SEUIL_NOM = 0.3                    # nom commande vs snapshot : ressemblance < 30 % = nom incohérent
TRI = ["n_clients", "confiance"]   # classement des règles affichées
DDM_JOURS_MAX = 90                                         # comme le WS1 : DDM dépassée de plus de 90 jours
SEUIL_EXTREME = 0.999                                      # comme le WS1 : 99,9e centile par catégorie


# ------------------------------------------------------------------ 1) préparation
def _cle(t: str) -> str:
    """Clé de comparaison : minuscules, sans accents, 'et' = '&', sans ponctuation, sans s/x final."""
    t = unicodedata.normalize("NFKD", str(t).lower()).encode("ascii", "ignore").decode()
    t = re.sub(r"\bet\b", "&", t)
    return " ".join(re.sub(r"(s|x)$", "", m) for m in re.sub(r"[^a-z0-9&]+", " ", t).split())


def unifier(s: pd.Series) -> pd.Series:
    """Remplace chaque valeur par l'écriture la plus fréquente parmi celles qui ont la même clé."""
    s = s.astype("object")
    s = s.where(s.notna() & ~s.astype(str).str.strip().isin(VALEURS_INCONNUES)).str.strip()
    cles = {v: _cle(v) for v in s.dropna().unique()}            # calcul sur les valeurs uniques (rapide)
    k = s.map(cles)
    comptes = s.value_counts()
    plus_frequente = (pd.DataFrame({"v": comptes.index, "n": comptes.to_numpy()})
                        .assign(k=lambda t: t["v"].map(cles))
                        .sort_values("n", ascending=False).drop_duplicates("k").set_index("k")["v"])
    return k.map(plus_frequente)


def code_interne(x) -> bool:
    """Code interne : 000…/111…, longueur non standard, lettres, ou préfixe 2 (produits pesés, code magasin
    souvent réutilisé pour des produits différents). Pour ces codes on garde le nom de la ligne."""
    x = str(x)
    return ((len(x) >= 8 and len(set(x)) == 1) or not x.isdigit() or len(x) not in (8, 12, 13, 14)
            or (len(x) in (12, 13) and x.startswith("2")))


def preparer_lignes(clean_orders: pd.DataFrame, nom_snapshots: pd.Series | None = None) -> pd.DataFrame:
    """Ajoute les 3 niveaux et les flags propres au WS6. Ne supprime aucune ligne.

    nom_snapshots : Series ean_code -> product_name tirée de dispo (WS1). Un EAN y a un seul nom,
    alors que les commandes ont des variantes d'écriture pour un même EAN.
    """
    d = clean_orders.copy()
    if nom_snapshots is None:
        nom_snapshots = pd.Series(dtype="object")
    # Niveau produit : le NOM, pas l'EAN.
    # 1) nom des snapshots ; 2) sinon nom le plus fréquent de l'EAN dans les commandes ;
    # 3) codes internes (000…, préfixe 2, non standard : réutilisés pour des produits différents) : nom de la ligne ;
    # 4) unifier rapproche les écritures proches entre EAN différents (produits pesés à plusieurs EAN).
    ean = d["ean_code"].astype(str)
    ean_partage = ean.map(code_interne)
    nom_cmd_par_ean = (d.loc[~ean_partage, ["ean_code", "product_name"]].dropna().value_counts()
                         .reset_index().drop_duplicates("ean_code").set_index("ean_code")["product_name"])
    nom_choisi = d["ean_code"].map(nom_snapshots).fillna(d["ean_code"].map(nom_cmd_par_ean))
    d["source_nom"] = np.select([ean_partage, d["ean_code"].map(nom_snapshots).notna()],
                                ["ligne (code interne)", "snapshots"], default="commandes")
    d["produit"] = unifier(d["product_name"].where(ean_partage, nom_choisi.fillna(d["product_name"])))
    # Nom incohérent : nom de la commande très différent du nom du snapshot pour le même EAN -> produit incertain
    nom_snap = d["ean_code"].map(nom_snapshots)
    paires = pd.DataFrame({"a": d["product_name"], "b": nom_snap})[~ean_partage & nom_snap.notna()].drop_duplicates()
    ress = {(a, b): difflib.SequenceMatcher(None, _cle(a), _cle(b)).ratio() for a, b in zip(paires["a"], paires["b"])}
    d["ressemblance_nom"] = [ress.get((a, b), np.nan) for a, b in zip(d["product_name"], nom_snap)]
    d["flag_nom_incoherent"] = d["ressemblance_nom"] < SEUIL_NOM
    d["concept"] = unifier(d["product_concept_clean"])
    d["categorie"] = unifier(d["category"])
    # Flags WS6
    d["flag_quantite_nulle"] = d["quantity"] <= 0                       # jamais un achat
    retrait_avant = d["pick_up_date"] < d["order_date"]
    d["flag_date_incoherente"] = retrait_avant.groupby(d["order_id"]).transform("any")   # toute la commande
    # DDM dépassée de plus de 90 jours (même seuil que le WS1)
    d["flag_ddm_depassee"] = (d["date_type"] == "DDM") & ((d["order_date"] - d["expiry_date_norm"]).dt.days > DDM_JOURS_MAX)
    # Quantité aberrante : au-dessus du 99,9e centile de la catégorie (même logique que flag_extreme du WS1)
    seuil_q = d.groupby("categorie")["quantity"].transform(lambda q: q.quantile(SEUIL_EXTREME))
    d["flag_quantite_aberrante"] = d["quantity"] > seuil_q
    d["flag_suspect_ws6"] = (d["flag_expired_dlc"] | d["flag_ddm_depassee"] | d["flag_quantite_aberrante"]
                             | d["flag_date_incoherente"] | d["flag_nom_incoherent"])
    return d


def construire_paniers(lignes: pd.DataFrame, exclure_suspects: bool = False) -> pd.DataFrame:
    """Lignes qui comptent comme un achat. Version prudente : sans lignes suspectes
    (DLC dépassée, DDM > 90 j, quantité aberrante, nom incohérent, commande à date incohérente)."""
    p = lignes[~lignes["flag_quantite_nulle"]]
    if exclure_suspects:
        p = p[~p["flag_suspect_ws6"]]
    return p


def resume_qualite(lignes: pd.DataFrame) -> dict:
    """Chiffres de qualité pour le dashboard : flags WS6 et constats sur les EAN / noms."""
    n = len(lignes)
    flags = [
        ("flag_quantite_nulle", "Quantity ≤ 0", "Not counted as a purchase"),
        ("flag_expired_dlc", "Use-by date (DLC) passed", "Kept & flagged"),
        ("flag_ddm_depassee", "Best-before date (DDM) passed > 90 days", "Kept & flagged"),
        ("flag_quantite_aberrante", "Outlier quantity (> 99.9th pct of category)", "Kept & flagged"),
        ("flag_date_incoherente", "Pickup before order date (whole order)", "Kept & flagged"),
        ("flag_nom_incoherent", "Order name very different from snapshot name (< 30 %)", "Kept & flagged"),
    ]
    table = [{"flag": f, "label": lib, "lignes": int(lignes[f].sum()), "pct": round(100 * float(lignes[f].mean()), 2),
              "traitement": t} for f, lib, t in flags if f in lignes]
    interne = lignes["ean_code"].astype(str).map(code_interne)
    std = lignes.loc[~interne, ["ean_code", "product_name"]].dropna()
    noms_par_ean = std.drop_duplicates().groupby("ean_code").size()
    multi = noms_par_ean[noms_par_ean > 1].index
    return {
        "lignes": n,
        "flags": table,
        "pct_suspects": round(100 * float(lignes["flag_suspect_ws6"].mean()), 2),
        "ean_plusieurs_noms": int(len(multi)),
        "pct_lignes_ean_plusieurs_noms": round(100 * float(std["ean_code"].isin(multi).sum() / n), 1),
        "codes_internes": int(lignes.loc[interne, "ean_code"].nunique()),
        "pct_lignes_codes_internes": round(100 * float(interne.mean()), 1),
        "source_nom": {k: round(100 * v, 1) for k, v in lignes["source_nom"].value_counts(normalize=True).items()},
        "noms_bruts": int(lignes["product_name"].nunique()),
        "produits": int(lignes["produit"].nunique()),
    }


# ------------------------------------------------------------------ 2) règles
def calculer_regles(df: pd.DataFrame, niveau: str, min_paniers: int | None = None,
                    min_clients: int = MIN_CLIENTS) -> pd.DataFrame:
    """Toutes les règles A -> B d'un niveau qui passent les seuils de commandes et de clients."""
    min_paniers = SEUILS[niveau] if min_paniers is None else min_paniers
    n_tot = df["order_id"].nunique()
    b = df[["order_id", "user_id", niveau]].dropna().drop_duplicates(["order_id", niveau])
    n_item = b[niveau].value_counts()
    b = b[b[niveau].map(n_item) >= min_paniers]
    b = b[b.groupby("order_id")[niveau].transform("size") >= 2]
    codes, valeurs = pd.factorize(b[niveau])
    b = pd.DataFrame({"order_id": b["order_id"].to_numpy(), "user_id": b["user_id"].to_numpy(),
                      "x": codes.astype("int32")})
    p = b.merge(b[["order_id", "x"]], on="order_id", suffixes=("_A", "_B"))
    p = p[p["x_A"] < p["x_B"]]
    paires = (p.groupby(["x_A", "x_B"])
               .agg(n_AB=("order_id", "size"), n_clients=("user_id", "nunique")).reset_index())
    paires = paires[(paires["n_AB"] >= min_paniers) & (paires["n_clients"] >= min_clients)]
    inv = paires.rename(columns={"x_A": "x_B", "x_B": "x_A"})
    r = pd.concat([paires, inv], ignore_index=True)
    r["A"], r["B"] = np.asarray(valeurs)[r["x_A"]], np.asarray(valeurs)[r["x_B"]]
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
    return (r["lift"] >= LIFT_FORT) & (r["confiance"] >= CONF_MIN)


def meilleures(r: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Les n meilleures règles fortes, classées par NOMBRE DE CLIENTS puis confiance.
    Les règles qui concernent le plus de clients sont les plus utiles au PM."""
    return r[est_forte(r)].sort_values(TRI, ascending=False).head(n)


def toutes_les_regles(paniers: pd.DataFrame) -> pd.DataFrame:
    """Règles des 3 niveaux en une table, avec noms lisibles, type (complément / variante) et statut concept."""
    R = {niv: calculer_regles(paniers, niv) for niv in NIVEAUX}

    mode = lambda s: s.mode().iat[0] if s.notna().any() else np.nan
    concept_de = paniers.dropna(subset=["produit"]).groupby("produit")["concept"].agg(mode)
    cat_produit = paniers.dropna(subset=["produit"]).groupby("produit")["categorie"].agg(mode)
    cat_concept = paniers.dropna(subset=["concept"]).groupby("concept")["categorie"].agg(mode)

    lift_concept = R["concept"].set_index(["A", "B"])["lift"]
    e = R["produit"]
    e["libelle_A"], e["libelle_B"] = e["A"], e["B"]
    e["concept_A"], e["concept_B"] = e["A"].map(concept_de), e["B"].map(concept_de)
    e["categorie_A"], e["categorie_B"] = e["A"].map(cat_produit), e["B"].map(cat_produit)
    e["lift_concept"] = [lift_concept.get((a, b), np.nan) for a, b in zip(e["concept_A"], e["concept_B"])]
    e["statut_concept"] = np.select(
        [e["concept_A"] == e["concept_B"], e["lift_concept"] >= LIFT_FORT, e["lift_concept"].notna()],
        ["variante (même concept)", "confirmée par le concept", "concept lié faiblement"],
        default="concept sous les seuils")

    c = R["concept"]
    c["libelle_A"], c["libelle_B"] = c["A"], c["B"]
    c["concept_A"], c["concept_B"] = c["A"], c["B"]
    c["categorie_A"], c["categorie_B"] = c["A"].map(cat_concept), c["B"].map(cat_concept)

    g = R["categorie"]
    g["libelle_A"], g["libelle_B"] = g["A"], g["B"]
    g["categorie_A"], g["categorie_B"] = g["A"], g["B"]

    out = pd.concat([e, c, g], ignore_index=True)
    out["forte"] = est_forte(out)
    out["type"] = np.where(out["categorie_A"] == out["categorie_B"], "même catégorie", "complément (autre catégorie)")
    out.loc[out["niveau"] == "categorie", "type"] = "catégorie"
    out.loc[out["concept_A"].notna() & (out["concept_A"] == out["concept_B"]), "type"] = "variante (même concept)"
    out["A"], out["B"] = out["A"].astype(str), out["B"].astype(str)
    return out


# ------------------------------------------------------------------ 3) comparaisons
def comparer_niveaux(paniers: pd.DataFrame, regles: pd.DataFrame) -> pd.DataFrame:
    """Un résumé par niveau : nb de règles, règles fortes, % de commandes couvertes, médianes du top 20."""
    n = paniers["order_id"].nunique()
    lignes = []
    for niv in NIVEAUX:
        r = regles[regles["niveau"] == niv]
        fortes = r[r["forte"]]
        top = meilleures(r)
        b = paniers[["order_id", niv]].dropna().drop_duplicates()
        bb = b[b[niv].astype(str).isin(set(fortes["A"]) | set(fortes["B"]))].assign(**{niv: lambda x: x[niv].astype(str)})
        couvertes = (bb.merge(bb, on="order_id").merge(fortes[["A", "B"]], left_on=[f"{niv}_x", f"{niv}_y"],
                                                       right_on=["A", "B"])["order_id"].nunique())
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
        ta, ts = set(zip(*meilleures(fa)[["A", "B"]].T.values)) if len(fa) else set(), \
                 set(zip(*meilleures(fs)[["A", "B"]].T.values)) if len(fs) else set()
        res.append({"niveau": niv, "fortes_avec_suspects": len(ka), "fortes_sans_suspects": len(ks),
                    "communes": len(ka & ks), "disparues": len(ka - ks), "apparues": len(ks - ka),
                    "pct_top20_commun": len(ta & ts) / max(1, len(ta)) * 100,
                    "lignes_retirees": int(len(p_avec) - len(p_sans)),
                    "commandes_retirees": int(p_avec["order_id"].nunique() - p_sans["order_id"].nunique())})
    return pd.DataFrame(res)
