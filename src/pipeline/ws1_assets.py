"""Dagster assets and quality checks for Workstream 1 (Availability & Data Quality)."""

import json
from pathlib import Path

import dagster as dg
from dagster import AssetExecutionContext
import pandas as pd

from src.pipeline.paths import (
    CUSTOMER_ORDERS_FILENAME,
    PICKUP_ORDERS_FILENAME,
    PRODUCT_REF_FILENAME,
    ROOT,
    SNAPSHOTS_FILENAME,
    resolve_raw_dir,
)
from src.pipeline.ws1 import (
    chiffres_pickup,
    clean_customer_orders,
    comparer_pickup,
    construire_calendrier,
    construire_dispo,
    construire_qualite,
    nettoyer,
    nettoyer_ref,
    variantes_de_categorie,
)

RAW_DIR = resolve_raw_dir(ROOT)
CLEANED_DIR = ROOT / "Data" / "Cleaned data"

FICHIER_SNAPSHOTS = RAW_DIR / SNAPSHOTS_FILENAME
FICHIER_PICKUP = RAW_DIR / PICKUP_ORDERS_FILENAME
FICHIER_REF = RAW_DIR / PRODUCT_REF_FILENAME
FICHIER_CUSTOMER_ORDERS = RAW_DIR / CUSTOMER_ORDERS_FILENAME

GROUP_WS1 = "workstream1"


def _write_parquet(df: pd.DataFrame, filename: str) -> Path:
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    path = CLEANED_DIR / filename
    df.to_parquet(path, index=False)
    return path


def _md_table(df: pd.DataFrame) -> dg.MetadataValue:
    return dg.MetadataValue.md("```\n" + df.to_string() + "\n```")


@dg.asset(group_name=GROUP_WS1, description="Snapshots bruts, tels quels (on n'y touche jamais).")
def snapshots_bruts(context: AssetExecutionContext) -> pd.DataFrame:
    df = pd.read_parquet(FICHIER_SNAPSHOTS)
    context.add_output_metadata({"lignes": len(df), "fichier": str(FICHIER_SNAPSHOTS)})
    return df


@dg.asset(group_name=GROUP_WS1, description="Commandes agrégées par point de retrait (100 % des ventes app).")
def commandes_pickup(context: AssetExecutionContext) -> pd.DataFrame:
    df = pd.read_parquet(FICHIER_PICKUP)
    context.add_output_metadata({"lignes": len(df), "fichier": str(FICHIER_PICKUP)})
    return df


@dg.asset(group_name=GROUP_WS1, description="Snapshots nettoyés : nettoyer() du notebook WS1 (catégories, ventes/retours, flags).")
def propre(context: AssetExecutionContext, snapshots_bruts: pd.DataFrame) -> pd.DataFrame:
    d = nettoyer(snapshots_bruts)
    flags = [c for c in d.columns if c.startswith("flag_")]
    context.add_output_metadata({
        "lignes": len(d),
        "flags (nb de lignes)": dg.MetadataValue.json({f: int(d[f].sum()) for f in flags}),
    })
    return d


@dg.asset(group_name=GROUP_WS1, description="Table de disponibilité : EAN × magasin × jour, statut et diagnostic. Écrit dispo.parquet.")
def dispo(context: AssetExecutionContext, propre: pd.DataFrame) -> pd.DataFrame:
    t = construire_dispo(propre)
    chemin = _write_parquet(t, "dispo.parquet")
    comparaison = pd.DataFrame({
        "toutes": t["diagnostic"].value_counts(normalize=True),
        "sans_douteux": t.loc[~t["douteux"], "diagnostic"].value_counts(normalize=True),
    }).round(3)
    context.add_output_metadata({
        "lignes": len(t),
        "part_douteux": round(float(t["douteux"].mean()), 4),
        "diagnostic avec / sans douteux": _md_table(comparaison),
        "fichier": str(chemin),
    })
    return t


@dg.asset(group_name=GROUP_WS1, description="Calendrier quotidien des snapshots. Écrit calendrier.parquet.")
def calendrier(context: AssetExecutionContext, propre: pd.DataFrame) -> pd.DataFrame:
    cal = construire_calendrier(propre)
    _write_parquet(cal, "calendrier.parquet")
    manquants = cal.loc[~cal["donnees_presentes"], "jour"].dt.strftime("%Y-%m-%d").tolist()
    context.add_output_metadata({
        "jours": len(cal),
        "jours_sans_donnees": len(manquants),
        "liste": dg.MetadataValue.json(manquants),
    })
    return cal


@dg.asset(group_name=GROUP_WS1, description="Ventes des snapshots vs commandes pickup, par SKU × magasin × jour.")
def validation_pickup(
    context: AssetExecutionContext, propre: pd.DataFrame, commandes_pickup: pd.DataFrame
) -> pd.DataFrame:
    r3 = comparer_pickup(propre, commandes_pickup)
    context.add_output_metadata(chiffres_pickup(r3))
    return r3


@dg.asset(group_name=GROUP_WS1, description="Fichier de référence produits brut.")
def reference_brute(context: AssetExecutionContext) -> pd.DataFrame:
    df = pd.read_parquet(FICHIER_REF)
    context.add_output_metadata({"lignes": len(df), "fichier": str(FICHIER_REF)})
    return df


@dg.asset(group_name=GROUP_WS1, description="Référence produits nettoyée (une ligne par EAN). Écrit ref_propre.parquet.")
def ref_propre(
    context: AssetExecutionContext, reference_brute: pd.DataFrame, propre: pd.DataFrame
) -> pd.DataFrame:
    r = nettoyer_ref(reference_brute, propre)
    _write_parquet(r, "ref_propre.parquet")
    flags = ["categorie_completee", "flag_unite_manquante", "flag_quantite_extreme", "flag_bio_inconnu", "flag_ean_interne"]
    context.add_output_metadata({
        "EAN": len(r),
        "part d'EAN par flag": dg.MetadataValue.json({f: round(float(r[f].mean()), 4) for f in flags}),
    })
    return r


@dg.asset(group_name=GROUP_WS1, description="Métriques qualité du dashboard WS1. Écrit qualite.json.")
def qualite(
    context: AssetExecutionContext,
    snapshots_bruts: pd.DataFrame,
    propre: pd.DataFrame,
    calendrier: pd.DataFrame,
    validation_pickup: pd.DataFrame,
    ref_propre: pd.DataFrame,
) -> dict:
    q = construire_qualite(snapshots_bruts, propre, calendrier, validation_pickup, ref_propre)
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    (CLEANED_DIR / "qualite.json").write_text(json.dumps(q, ensure_ascii=False, indent=2), encoding="utf-8")
    context.add_output_metadata({"problemes": _md_table(pd.DataFrame(q["problemes"]))})
    return q


@dg.asset_check(asset=validation_pickup, description="Au moins 95 % des unités vendues sont confirmées par les commandes pickup.")
def ventes_confirmees_par_pickup(validation_pickup: pd.DataFrame) -> dg.AssetCheckResult:
    c = chiffres_pickup(validation_pickup)
    return dg.AssetCheckResult(
        passed=bool(c["part_unites_confirmees"] >= 0.95), metadata=c, severity=dg.AssetCheckSeverity.ERROR
    )


@dg.asset_check(asset=validation_pickup, description="Au moins 90 % des lignes ont exactement autant de ventes que de commandes.")
def lignes_identiques_pickup(validation_pickup: pd.DataFrame) -> dg.AssetCheckResult:
    c = chiffres_pickup(validation_pickup)
    return dg.AssetCheckResult(
        passed=bool(c["part_lignes_identiques"] >= 0.90), metadata=c, severity=dg.AssetCheckSeverity.WARN
    )


@dg.asset_check(asset=dispo, description="Une seule ligne par EAN × magasin × jour.")
def dispo_cle_unique(dispo: pd.DataFrame) -> dg.AssetCheckResult:
    n = int(dispo.duplicated(["ean_code", "shop_branch", "snapshot_date"]).sum())
    return dg.AssetCheckResult(passed=n == 0, metadata={"doublons": n})


@dg.asset_check(asset=dispo, description="Aucune valeur vide ni négative dans les stocks et les ventes.")
def dispo_quantites_valides(dispo: pd.DataFrame) -> dg.AssetCheckResult:
    cols = ["stock_debut", "stock_fin", "ventes", "retours"]
    vides = int(dispo[cols].isna().sum().sum())
    negatifs = int((dispo[cols] < 0).sum().sum())
    return dg.AssetCheckResult(passed=vides + negatifs == 0, metadata={"vides": vides, "negatifs": negatifs})


@dg.asset_check(asset=dispo, description="Moins de 5 % de lignes douteuses.")
def dispo_part_douteux(dispo: pd.DataFrame) -> dg.AssetCheckResult:
    part = round(float(dispo["douteux"].mean()), 4)
    return dg.AssetCheckResult(
        passed=part < 0.05, metadata={"part_douteux": part}, severity=dg.AssetCheckSeverity.WARN
    )


@dg.asset_check(asset=propre, description="Pas de nouvelle variante d'orthographe d'une catégorie.")
def categories_sans_variante(propre: pd.DataFrame) -> dg.AssetCheckResult:
    variantes = variantes_de_categorie(propre)
    return dg.AssetCheckResult(
        passed=not variantes, metadata={"variantes": dg.MetadataValue.json(variantes)}, severity=dg.AssetCheckSeverity.WARN
    )


@dg.asset_check(
    asset=ref_propre,
    additional_ins={"propre": dg.AssetIn("propre")},
    description="Une seule ligne par EAN, et tous les EAN des snapshots sont dans la référence.",
)
def ref_couvre_snapshots(ref_propre: pd.DataFrame, propre: pd.DataFrame) -> dg.AssetCheckResult:
    doublons = int(ref_propre["ean_code"].duplicated().sum())
    absents = int((~propre["ean_code"].astype(str).drop_duplicates().isin(ref_propre["ean_code"])).sum())
    return dg.AssetCheckResult(
        passed=doublons + absents == 0,
        metadata={"EAN en double": doublons, "EAN des snapshots absents": absents},
    )


@dg.asset_check(asset=calendrier, description="Le dernier jour reçu est complet.")
def dernier_jour_complet(calendrier: pd.DataFrame) -> dg.AssetCheckResult:
    jours = calendrier[calendrier["donnees_presentes"]]
    dernier = int(jours["nb_lignes"].iloc[-1])
    habituel = float(jours["nb_lignes"].iloc[-29:-1].median())
    return dg.AssetCheckResult(
        passed=bool(dernier >= 0.5 * habituel),
        severity=dg.AssetCheckSeverity.WARN,
        metadata={"dernier_jour": str(jours["jour"].iloc[-1].date()), "lignes_dernier_jour": dernier},
    )


@dg.asset(group_name=GROUP_WS1, description="Commandes clients brutes (échantillon 1 000 clients).")
def raw_customer_orders(context: AssetExecutionContext) -> pd.DataFrame:
    df = pd.read_parquet(FICHIER_CUSTOMER_ORDERS)
    context.add_output_metadata({
        "rows": len(df),
        "customers": int(df["user_id"].nunique()),
        "file": str(FICHIER_CUSTOMER_ORDERS),
    })
    return df


@dg.asset(
    group_name=GROUP_WS1,
    description="Commandes clients nettoyées une seule fois dans WS1 (libellés canoniques + flags partagés pour WS5 et WS6).",
)
def clean_orders(
    context: AssetExecutionContext,
    raw_customer_orders: pd.DataFrame,
    ref_propre: pd.DataFrame,
    dispo: pd.DataFrame,
) -> pd.DataFrame:
    ws1_cats = dispo[["ean_code", "product_name", "category"]].drop_duplicates("ean_code")
    df = clean_customer_orders(raw_customer_orders, ref_propre, ws1_categories=ws1_cats)
    flag_cols = [c for c in df.columns if c.startswith("flag_")]
    context.add_output_metadata({
        "rows": len(df),
        "date_range": f"{df['order_date'].min().date()} -> {df['order_date'].max().date()}",
        "flags": dg.MetadataValue.json({c: int(df[c].sum()) for c in flag_cols}),
    })
    return df


WS1_ASSETS = [
    snapshots_bruts,
    commandes_pickup,
    reference_brute,
    raw_customer_orders,
    propre,
    dispo,
    calendrier,
    validation_pickup,
    ref_propre,
    clean_orders,
    qualite,
]

WS1_CHECKS = [
    ventes_confirmees_par_pickup,
    lignes_identiques_pickup,
    dispo_cle_unique,
    dispo_quantites_valides,
    dispo_part_douteux,
    categories_sans_variante,
    ref_couvre_snapshots,
    dernier_jour_complet,
]
