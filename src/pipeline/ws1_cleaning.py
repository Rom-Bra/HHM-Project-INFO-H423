"""Fonctions du nettoyage HHM, les mêmes règles que le notebook Workstream1.

    nettoyer(brut)                          -> propre   (snapshots + colonnes ventes, retours, flag_...)
    construire_dispo(propre)                -> dispo    (EAN × magasin × jour, statut, diagnostic)
    construire_calendrier(propre)           -> calendrier (un jour par ligne, jours sans données)
    comparer_pickup(propre, pickup)         -> r3       (ventes vs commandes pickup, SKU × magasin × jour)
    nettoyer_ref(ref, propre)               -> ref_propre (une ligne par EAN : catégorie complétée, le reste signalé)
    construire_qualite(brut, propre, calendrier, r3, ref_propre) -> dictionnaire enregistré dans qualite.json
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Variantes d'orthographe trouvées dans les données -> une seule écriture
CORRECTIONS_CATEGORIES = {
    "Viandes/ poissons & végés": "Viandes poissons & végés",
    "Viandes, poissons & végés": "Viandes poissons & végés",
    "Apéritif": "Apéritifs",
    "Fruits et légumes": "Fruits & légumes",
    "Fruits & Légumes": "Fruits & légumes",
}

SEUIL_EXTREME = 0.999   # flag_extreme : les 0,1 % de stocks de début les plus hauts
DDM_JOURS_MAX = 90      # flag_ddm_suspecte : DDM dépassée de plus de 90 jours
QUANTITE_REF_MAX = {"kg": 50, "l": 50, "g": 50_000, "ml": 50_000, "cl": 5_000, "piece": 1_000}
QUANTITE_REF_MAX_DEFAUT = 50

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


# ------------------------------------------------------------------ 1) nettoyage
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
    debut = d["quantity_put_on_sale_start_of_day"]
    fin = d["quantity_end_sales"]

    # 4) Quantités incohérentes sur la ligne (S7)
    d["flag_incoherent"] = (debut - d["quantity_sold"]) != fin

    # 5) Stock qui ne suit pas la veille, même lot et même magasin (S8)
    d = d.sort_values(["sku", "shop_branch", "snapshot_date"])
    fin_veille = d.groupby(["sku", "shop_branch"])["quantity_end_sales"].shift(1)
    d["flag_discontinu"] = fin_veille.notna() & (d["quantity_put_on_sale_start_of_day"] != fin_veille)

    # 6) Stocks extrêmes (S9)
    seuil = d.groupby("category")["quantity_put_on_sale_start_of_day"].transform(lambda s: s.quantile(0.999))
    d["flag_extreme"] = d["quantity_put_on_sale_start_of_day"] > seuil

    # 7) DLC dépassée (S10)
    d["flag_dlc_suspecte"] = (d["date_type"] == "DLC") & (d["expiry_date"] < d["snapshot_date"])

    # 8) DDM dépassée de plus de 90 jours (date probablement mal saisie)
    d["flag_ddm_suspecte"] = (d["date_type"] == "DDM") & (
        (d["snapshot_date"] - d["expiry_date"]).dt.days > DDM_JOURS_MAX)

    return d


# ------------------------------------------------------------------ 2) table de disponibilité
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
    dispo["douteux"] = dispo[["vente_negative", "donnee_douteuse", "stock_discontinu", "stock_extreme"]].any(axis=1)

    dispo["statut"] = "en_vente"
    dispo.loc[(dispo["stock_debut"] > 0) & (dispo["stock_fin"] == 0), "statut"] = "epuise_dans_la_journee"
    dispo.loc[dispo["stock_debut"] == 0, "statut"] = "rupture"

    dispo["diagnostic"] = np.select(
        [dispo["statut"] == "rupture", dispo["statut"] == "epuise_dans_la_journee", dispo["ventes"] == 0],
        ["pas_de_stock", "stock_insuffisant", "demande_faible"], default="vente_normale")
    return dispo


# ------------------------------------------------------------------ 3) calendrier
def construire_calendrier(propre: pd.DataFrame) -> pd.DataFrame:
    """Un jour par ligne, du premier au dernier snapshot. donnees_presentes = Faux si aucun snapshot."""
    cal = pd.DataFrame({"jour": pd.date_range(propre["snapshot_date"].min(), propre["snapshot_date"].max())})
    cal["nb_lignes"] = cal["jour"].map(propre.groupby("snapshot_date").size()).fillna(0).astype(int)
    cal["donnees_presentes"] = cal["nb_lignes"] > 0
    cal["dimanche"] = cal["jour"].dt.dayofweek == 6
    return cal


# ------------------------------------------------------------------ 4) validation par les commandes pickup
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
    c = (pp.dropna(subset=cles).groupby(cles + ["jour"])["quantity_ordered"].sum()
           .rename_axis(index={"jour": "snapshot_date"}))
    m = pd.concat([v.rename("ventes"), c.rename("commandes")], axis=1).fillna(0)
    return m[(m["ventes"] > 0) | (m["commandes"] > 0)]


def chiffres_pickup(r3: pd.DataFrame) -> dict:
    v = r3[(r3["ventes"] > 0) & (r3["commandes"] > 0)]
    ecart = int(r3["ventes"].sum() - r3["commandes"].sum())
    return {
        "part_unites_confirmees": round(float(1 - abs(ecart) / r3["ventes"].sum()), 4),
        "part_lignes_identiques": round(float((v["ventes"] == v["commandes"]).mean()), 4),
        "ecart_unites": ecart,
    }


# ------------------------------------------------------------------ 5) chiffres de qualité (onglet Qualité)
def construire_qualite(brut: pd.DataFrame, propre: pd.DataFrame, calendrier: pd.DataFrame,
                       r3: pd.DataFrame, ref_propre: pd.DataFrame | None = None) -> dict:
    avant = brut["category"].value_counts()
    apres = propre["category"].value_counts()
    effet = (pd.DataFrame({"avant": avant, "apres": apres}).dropna()
               .assign(diff=lambda t: t["apres"] - t["avant"])
               .sort_values("diff", ascending=False).head(5))
    return {
        "lignes_snapshots": int(len(propre)),
        "validation_pickup": chiffres_pickup(r3),
        "problemes": [
            {"probleme": "Catégories mal orthographiées", "lignes": int(brut["category"].isin(CORRECTIONS_CATEGORIES.keys()).sum()), "traitement": "Corrigé"},
            {"probleme": "Ventes négatives (corrections de stock)", "lignes": int((propre["quantity_sold"] < 0).sum()), "traitement": "Signalé (ventes = 0)"},
            {"probleme": "Quantités incohérentes", "lignes": int(propre["flag_incoherent"].sum()), "traitement": "Signalé"},
            {"probleme": "Stock discontinu", "lignes": int(propre["flag_discontinu"].sum()), "traitement": "Signalé"},
            {"probleme": "Stocks extrêmes", "lignes": int(propre["flag_extreme"].sum()), "traitement": "Signalé"},
            {"probleme": "DLC dépassée (ventes réelles, date fausse)", "lignes": int(propre["flag_dlc_suspecte"].sum()), "traitement": "Signalé (hors douteux)"},
            {"probleme": "DDM dépassée de plus de 90 jours (date fausse)", "lignes": int(propre["flag_ddm_suspecte"].sum()), "traitement": "Signalé (hors douteux)"},
            {"probleme": "origin_quantity < stock de début", "lignes": int((propre["origin_quantity"] < propre["quantity_put_on_sale_start_of_day"]).sum()), "traitement": "Rapport"},
            {"probleme": "Jours sans aucune donnée", "lignes": int((~calendrier["donnees_presentes"]).sum()), "traitement": "Marqué (jours)"},
        ] + (problemes_ref(ref_propre, propre) if ref_propre is not None else []),
        "effet_categories": [{"categorie": c, "avant": int(r["avant"]), "apres": int(r["apres"])}
                             for c, r in effet.iterrows()],
    }


# ------------------------------------------------------------------ 6) référence produits
def nettoyer_ref(ref: pd.DataFrame, propre: pd.DataFrame) -> pd.DataFrame:
    """product_reference nettoyée, une ligne par EAN. Rien n'est supprimé ni vidé :
    on complète la catégorie quand c'est possible et on signale le reste.
    Les flags restent ICI (pas dans dispo) : ils décrivent le produit, pas sa disponibilité."""
    r = ref.copy()
    r["ean_code"] = r["ean_code"].astype(str)

    # main_category vide -> catégorie des snapshots (complète et déjà corrigée par nettoyer())
    cat_snap = (propre.assign(ean_code=propre["ean_code"].astype(str))
                      .drop_duplicates("ean_code").set_index("ean_code")["category"])
    r["categorie_completee"] = r["main_category"].isna() & r["ean_code"].isin(cat_snap.index)
    r["main_category"] = r["main_category"].fillna(r["ean_code"].map(cat_snap))
    r["main_category"] = r["main_category"].replace(CORRECTIONS_CATEGORIES)

    # unit / unit_quantity vides : laissés vides (on ne peut pas inventer un poids)
    r["flag_unite_manquante"] = r["unit"].isna() | r["unit_quantity"].isna()

    # Quantités absurdes (ex. 4 474 kg) : valeur GARDÉE telle quelle, seulement signalée
    seuil = r["unit"].map(QUANTITE_REF_MAX).fillna(QUANTITE_REF_MAX_DEFAUT)   # Seuil que l'on adapte à l'unité
    r["flag_quantite_extreme"] = r["unit_quantity"] > seuil

    # bio vide : laissé vide (vide ≠ « pas bio »)
    r["flag_bio_inconnu"] = r["bio"].isna()

    # EAN « bizarres » (ni 8 ni 13 chiffres = codes internes) : gardés
    r["flag_ean_interne"] = ~r["ean_code"].str.fullmatch(r"\d{8}|\d{13}")
    return r


def problemes_ref(ref_propre: pd.DataFrame, propre: pd.DataFrame) -> list:
    """Lignes de l'onglet Qualité pour product_reference : nb d'EAN concernés et leur part des ventes."""
    ventes = propre.assign(ean_code=propre["ean_code"].astype(str)).groupby("ean_code")["ventes"].sum()

    def ligne(nom, masque, traitement):
        eans = ref_propre.loc[masque, "ean_code"]
        part = ventes.reindex(eans).sum() / ventes.sum() if ventes.sum() else 0
        return {"probleme": f"Réf. produit : {nom}", "lignes": int(masque.sum()),
                "traitement": f"{traitement} ({part:.1%} des ventes)"}

    return [
        ligne("catégorie vide (EAN)", ref_propre["categorie_completee"], "Complété avec les snapshots"),
        ligne("unité ou quantité vide (EAN)", ref_propre["flag_unite_manquante"], "Laissé vide + signalé"),
        ligne("quantité absurde (EAN)", ref_propre["flag_quantite_extreme"], "Gardé + signalé"),
        ligne("bio vide (EAN)", ref_propre["flag_bio_inconnu"], "Laissé vide + signalé"),
        ligne("EAN interne (EAN)", ref_propre["flag_ean_interne"], "Gardé + signalé"),
    ]


# ------------------------------------------------------------------ 7) aide aux contrôles
def variantes_de_categorie(propre: pd.DataFrame) -> dict:
    """Catégories qui ne diffèrent que par la casse, la ponctuation ou les espaces
    (ex. 'Fruits & Légumes' / 'Fruits & légumes') : une nouvelle variante à ajouter dans CORRECTIONS_CATEGORIES."""
    noms = pd.Series(propre["category"].dropna().unique())
    cle = (noms.str.lower().str.replace(r"\bet\b", "&", regex=True)
               .str.replace(r"[^\w&]", "", regex=True))
    groupes = noms.groupby(cle).agg(list)
    return {k: v for k, v in groupes.items() if len(v) > 1}


# ------------------------------------------------------------------ 8) bridge pour workstreams aval (WS5)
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
