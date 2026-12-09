"""Pipeline Dagster HHM - Workstream 1 : nettoyage quotidien et table de disponibilité.

Lancer depuis la racine du projet (le dossier qui contient Data/ et hhm_pipeline/) :
    dagster dev -m hhm_pipeline.definitions
puis ouvrir http://localhost:3000 et cliquer sur « Materialize all ».

Chaîne des assets (chaque étape = une fonction de nettoyage.py) :
    snapshots_bruts ─► propre ─┬─► dispo ──────────────────────► dispo.parquet
                               ├─► calendrier ─────────────────► calendrier.parquet
    commandes_pickup ──────────┼─► validation_pickup ─┐
    reference_brute ───────────┴─► ref_propre ─────────┴─► qualite ► qualite.json
                                    └──────────────────────────────► ref_propre.parquet
Les 4 fichiers sont écrits dans Data/Cleaned data/, là où le dashboard Streamlit les lit.
"""
import json
import os
from pathlib import Path

import dagster as dg
import pandas as pd

from hhm_pipeline.nettoyage import (
    chiffres_pickup, comparer_pickup, construire_calendrier, construire_dispo,
    construire_qualite, nettoyer, nettoyer_ref, variantes_de_categorie,
)

# ------------------------------------------------------------------ chemins
# Racine du projet = dossier parent de hhm_pipeline/ (modifiable avec la variable HHM_ROOT)
ROOT = Path(os.environ.get("HHM_ROOT", Path(__file__).resolve().parents[1]))
ENTREE = ROOT / "Data" / "Project Data-20261203"
SORTIE = ROOT / "Data" / "Cleaned data"
FICHIER_SNAPSHOTS = ENTREE / "product_snapshots_bruxelles_2024-01_2026-08.parquet"
FICHIER_PICKUP = ENTREE / "pickup_point_orders_2024-01_2026-08.parquet"
FICHIER_REF = ENTREE / "product_reference.parquet"

GROUPE = "workstream1"


def _ecrire(df: pd.DataFrame, nom: str) -> Path:
    SORTIE.mkdir(parents=True, exist_ok=True)
    chemin = SORTIE / nom
    df.to_parquet(chemin, index=False)
    return chemin


def _tableau(df: pd.DataFrame) -> dg.MetadataValue:
    return dg.MetadataValue.md("```\n" + df.to_string() + "\n```")


# ------------------------------------------------------------------ assets
@dg.asset(group_name=GROUPE, description="Snapshots bruts, tels quels (on n'y touche jamais).")
def snapshots_bruts(context: dg.AssetExecutionContext) -> pd.DataFrame:
    df = pd.read_parquet(FICHIER_SNAPSHOTS)
    context.add_output_metadata({"lignes": len(df), "fichier": str(FICHIER_SNAPSHOTS)})
    return df


@dg.asset(group_name=GROUPE, description="Commandes agrégées par point de retrait (servent à valider les ventes).")
def commandes_pickup(context: dg.AssetExecutionContext) -> pd.DataFrame:
    df = pd.read_parquet(FICHIER_PICKUP)
    context.add_output_metadata({"lignes": len(df)})
    return df


@dg.asset(group_name=GROUPE, description="Snapshots nettoyés : nettoyer() du notebook (catégories, ventes/retours, 6 flags).")
def propre(context: dg.AssetExecutionContext, snapshots_bruts: pd.DataFrame) -> pd.DataFrame:
    d = nettoyer(snapshots_bruts)
    flags = [c for c in d.columns if c.startswith("flag_")]
    context.add_output_metadata({
        "lignes": len(d),
        "flags (nb de lignes)": dg.MetadataValue.json({f: int(d[f].sum()) for f in flags}),
    })
    return d


@dg.asset(group_name=GROUPE, description="Table de disponibilité : EAN × magasin × jour, statut et diagnostic. Écrit dispo.parquet.")
def dispo(context: dg.AssetExecutionContext, propre: pd.DataFrame) -> pd.DataFrame:
    t = construire_dispo(propre)
    chemin = _ecrire(t, "dispo.parquet")
    comparaison = pd.DataFrame({
        "toutes": t["diagnostic"].value_counts(normalize=True),
        "sans_douteux": t.loc[~t["douteux"], "diagnostic"].value_counts(normalize=True),
    }).round(3)
    context.add_output_metadata({
        "lignes": len(t),
        "part_douteux": round(float(t["douteux"].mean()), 4),
        "diagnostic avec / sans douteux": _tableau(comparaison),
        "fichier": str(chemin),
    })
    return t


@dg.asset(group_name=GROUPE, description="Un jour par ligne ; donnees_presentes = Faux pour les jours sans aucun snapshot. Écrit calendrier.parquet.")
def calendrier(context: dg.AssetExecutionContext, propre: pd.DataFrame) -> pd.DataFrame:
    cal = construire_calendrier(propre)
    _ecrire(cal, "calendrier.parquet")
    manquants = cal.loc[~cal["donnees_presentes"], "jour"].dt.strftime("%Y-%m-%d").tolist()
    context.add_output_metadata({"jours": len(cal), "jours_sans_donnees": len(manquants),
                                 "liste": dg.MetadataValue.json(manquants)})
    return cal


@dg.asset(group_name=GROUPE, description="Ventes des snapshots vs commandes pickup, par SKU × magasin × jour (r3 du notebook).")
def validation_pickup(context: dg.AssetExecutionContext, propre: pd.DataFrame,
                      commandes_pickup: pd.DataFrame) -> pd.DataFrame:
    r3 = comparer_pickup(propre, commandes_pickup)
    context.add_output_metadata(chiffres_pickup(r3))
    return r3


@dg.asset(group_name=GROUPE, description="Fichier de référence produits brut.")
def reference_brute(context: dg.AssetExecutionContext) -> pd.DataFrame:
    df = pd.read_parquet(FICHIER_REF)
    context.add_output_metadata({"lignes": len(df)})
    return df


@dg.asset(group_name=GROUPE, description="Référence produits, une ligne par EAN : catégorie vide complétée, unités/quantités/bio vides et EAN internes signalés, rien de vidé. Écrit ref_propre.parquet.")
def ref_propre(context: dg.AssetExecutionContext, reference_brute: pd.DataFrame, propre: pd.DataFrame) -> pd.DataFrame:
    r = nettoyer_ref(reference_brute, propre)
    _ecrire(r, "ref_propre.parquet")
    flags = ["categorie_completee", "flag_unite_manquante", "flag_quantite_extreme", "flag_bio_inconnu", "flag_ean_interne"]
    context.add_output_metadata({"EAN": len(r),
                                 "part d'EAN par flag": dg.MetadataValue.json({f: round(float(r[f].mean()), 4) for f in flags})})
    return r


@dg.asset(group_name=GROUPE, description="Chiffres de l'onglet Qualité du dashboard. Écrit qualite.json.")
def qualite(context: dg.AssetExecutionContext, snapshots_bruts: pd.DataFrame, propre: pd.DataFrame,
            calendrier: pd.DataFrame, validation_pickup: pd.DataFrame, ref_propre: pd.DataFrame) -> dict:
    q = construire_qualite(snapshots_bruts, propre, calendrier, validation_pickup, ref_propre)
    SORTIE.mkdir(parents=True, exist_ok=True)
    (SORTIE / "qualite.json").write_text(json.dumps(q, ensure_ascii=False, indent=2), encoding="utf-8")
    context.add_output_metadata({"problemes": _tableau(pd.DataFrame(q["problemes"]))})
    return q


# ------------------------------------------------------------------ contrôles automatiques
# ERROR = rouge (grave) ; WARN = orange (à regarder).
@dg.asset_check(asset=validation_pickup, description="Au moins 95 % des unités vendues sont confirmées par les commandes pickup.")
def ventes_confirmees_par_pickup(validation_pickup: pd.DataFrame) -> dg.AssetCheckResult:
    c = chiffres_pickup(validation_pickup)
    return dg.AssetCheckResult(passed=bool(c["part_unites_confirmees"] >= 0.95), metadata=c,
                               severity=dg.AssetCheckSeverity.ERROR)


@dg.asset_check(asset=validation_pickup, description="Au moins 90 % des lignes ont exactement autant de ventes que de commandes.")
def lignes_identiques_pickup(validation_pickup: pd.DataFrame) -> dg.AssetCheckResult:
    c = chiffres_pickup(validation_pickup)
    return dg.AssetCheckResult(passed=bool(c["part_lignes_identiques"] >= 0.90), metadata=c,
                               severity=dg.AssetCheckSeverity.WARN)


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
    return dg.AssetCheckResult(passed=part < 0.05, metadata={"part_douteux": part},
                               severity=dg.AssetCheckSeverity.WARN)


@dg.asset_check(asset=propre, description="Pas de nouvelle variante d'orthographe d'une catégorie (sinon : compléter CORRECTIONS_CATEGORIES).")
def categories_sans_variante(propre: pd.DataFrame) -> dg.AssetCheckResult:
    variantes = variantes_de_categorie(propre)
    return dg.AssetCheckResult(passed=not variantes, metadata={"variantes": dg.MetadataValue.json(variantes)},
                               severity=dg.AssetCheckSeverity.WARN)


@dg.asset_check(asset=ref_propre, additional_ins={"propre": dg.AssetIn("propre")},
                description="Une seule ligne par EAN, et tous les EAN des snapshots sont dans la référence.")
def ref_couvre_snapshots(ref_propre: pd.DataFrame, propre: pd.DataFrame) -> dg.AssetCheckResult:
    doublons = int(ref_propre["ean_code"].duplicated().sum())
    absents = int((~propre["ean_code"].astype(str).drop_duplicates().isin(ref_propre["ean_code"])).sum())
    return dg.AssetCheckResult(passed=doublons + absents == 0,
                               metadata={"EAN en double": doublons, "EAN des snapshots absents": absents})


@dg.asset_check(asset=calendrier, description="Le dernier jour reçu est complet : au moins la moitié des lignes habituelles (médiane des 28 jours précédents).")
def dernier_jour_complet(calendrier: pd.DataFrame) -> dg.AssetCheckResult:
    jours = calendrier[calendrier["donnees_presentes"]]
    dernier = int(jours["nb_lignes"].iloc[-1])
    habituel = float(jours["nb_lignes"].iloc[-29:-1].median())
    return dg.AssetCheckResult(passed=bool(dernier >= 0.5 * habituel), severity=dg.AssetCheckSeverity.WARN,
                               metadata={"dernier_jour": str(jours["jour"].iloc[-1].date()),
                                         "lignes_dernier_jour": dernier, "lignes_habituelles": habituel})


# ------------------------------------------------------------------ job + planning quotidien
tous_les_assets = [snapshots_bruts, commandes_pickup, reference_brute, propre, dispo, calendrier,
                   validation_pickup, ref_propre, qualite]
tous_les_controles = [ventes_confirmees_par_pickup, lignes_identiques_pickup, dispo_cle_unique,
                      dispo_quantites_valides, dispo_part_douteux, categories_sans_variante, ref_couvre_snapshots,
                      dernier_jour_complet]

nettoyage_quotidien = dg.define_asset_job("nettoyage_quotidien", selection=dg.AssetSelection.all())

chaque_matin = dg.ScheduleDefinition(
    job=nettoyage_quotidien, cron_schedule="0 6 * * *", execution_timezone="Europe/Brussels",
)

defs = dg.Definitions(
    assets=tous_les_assets,
    asset_checks=tous_les_controles,
    jobs=[nettoyage_quotidien],
    schedules=[chaque_matin],
)
