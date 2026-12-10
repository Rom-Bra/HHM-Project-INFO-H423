"""Dagster assets and checks for Workstream 6 (Produits achetés ensemble).

Lineage:
    [WS1: clean_orders] -> lignes_ws6 -> paniers_ws6 -> regles_ws6 -> niveaux_ws6
                                    \\-> suspects_ws6          paniers_ws6 -> stabilite_ws6
      -> ws6_exports (écrit Data/Cleaned data/ws6_*.parquet + ws6_meta.json)
"""

import json

import dagster as dg
from dagster import AssetExecutionContext
import pandas as pd

from src.pipeline.paths import ROOT
from src.pipeline.ws6 import (
    CONF_MIN,
    LIFT_FORT,
    MIN_CLIENTS,
    SEUILS,
    comparer_niveaux,
    comparer_suspects,
    construire_paniers,
    preparer_lignes,
    stabilite_temps,
    toutes_les_regles,
)

CLEANED_DIR = ROOT / "Data" / "Cleaned data"
GROUP_WS6 = "workstream6"

EXCLURE_SUSPECTS = False      # True = version prudente (sans DLC dépassée, DDM > 90 j, quantité aberrante, date incohérente)
NIVEAU_RETENU = "concept"     # niveau utilisé pour le test de stabilité dans le temps


def _md_table(df: pd.DataFrame) -> dg.MetadataValue:
    return dg.MetadataValue.md("```\n" + df.to_string() + "\n```")


@dg.asset(group_name=GROUP_WS6, description="Lignes de commande avec les 3 niveaux (produit, concept, catégorie) et les flags WS6.")
def lignes_ws6(context: AssetExecutionContext, clean_orders: pd.DataFrame) -> pd.DataFrame:
    d = preparer_lignes(clean_orders)
    context.add_output_metadata({
        "lignes": len(d),
        "remplissage": dg.MetadataValue.json({n: round(float(d[n].notna().mean()), 4) for n in ["produit", "concept", "categorie"]}),
        "flags": dg.MetadataValue.json({f: int(d[f].sum()) for f in ["flag_quantite_nulle", "flag_expired_dlc", "flag_ddm_depassee", "flag_quantite_aberrante", "flag_date_incoherente", "flag_suspect_ws6"]}),
    })
    return d


@dg.asset(group_name=GROUP_WS6, description="Paniers : lignes qui comptent comme un achat (quantité > 0, suspects exclus si EXCLURE_SUSPECTS).")
def paniers_ws6(context: AssetExecutionContext, lignes_ws6: pd.DataFrame) -> pd.DataFrame:
    p = construire_paniers(lignes_ws6, EXCLURE_SUSPECTS)
    context.add_output_metadata({"exclure_suspects": EXCLURE_SUSPECTS, "lignes": len(p), "commandes": int(p["order_id"].nunique())})
    return p


@dg.asset(group_name=GROUP_WS6, description="Règles A -> B aux 3 niveaux (support, confiance, lift, cosine, statut concept).")
def regles_ws6(context: AssetExecutionContext, paniers_ws6: pd.DataFrame) -> pd.DataFrame:
    r = toutes_les_regles(paniers_ws6)
    context.add_output_metadata({
        "regles_par_niveau": dg.MetadataValue.json(r.groupby("niveau").size().to_dict()),
        "fortes_par_niveau": dg.MetadataValue.json(r[r["forte"]].groupby("niveau").size().to_dict()),
    })
    return r


@dg.asset(group_name=GROUP_WS6, description="Comparaison des niveaux : où les règles sont-elles les plus nettes ?")
def niveaux_ws6(context: AssetExecutionContext, paniers_ws6: pd.DataFrame, regles_ws6: pd.DataFrame) -> pd.DataFrame:
    n = comparer_niveaux(paniers_ws6, regles_ws6)
    context.add_output_metadata({"comparaison": _md_table(n.round(2))})
    return n


@dg.asset(group_name=GROUP_WS6, description="Règles fortes avec / sans lignes suspectes (mêmes critères).")
def suspects_ws6(context: AssetExecutionContext, lignes_ws6: pd.DataFrame) -> pd.DataFrame:
    s = comparer_suspects(lignes_ws6)
    context.add_output_metadata({"comparaison": _md_table(s.round(1))})
    return s


@dg.asset(group_name=GROUP_WS6, description="Stabilité dans le temps : top 30 de la période 1 revues en période 2.")
def stabilite_ws6(context: AssetExecutionContext, paniers_ws6: pd.DataFrame) -> pd.DataFrame:
    s = stabilite_temps(paniers_ws6, NIVEAU_RETENU)
    context.add_output_metadata({"niveau": NIVEAU_RETENU, "pct_stables": round(float(s["stable"].mean() * 100), 1)})
    return s


@dg.asset(group_name=GROUP_WS6, description="Écrit ws6_regles.parquet, ws6_niveaux.parquet, ws6_suspects.parquet, ws6_stabilite.parquet et ws6_meta.json.")
def ws6_exports(
    context: AssetExecutionContext,
    paniers_ws6: pd.DataFrame,
    regles_ws6: pd.DataFrame,
    niveaux_ws6: pd.DataFrame,
    suspects_ws6: pd.DataFrame,
    stabilite_ws6: pd.DataFrame,
) -> str:
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    regles_ws6.to_parquet(CLEANED_DIR / "ws6_regles.parquet", index=False)
    niveaux_ws6.to_parquet(CLEANED_DIR / "ws6_niveaux.parquet", index=False)
    suspects_ws6.to_parquet(CLEANED_DIR / "ws6_suspects.parquet", index=False)
    stabilite_ws6.to_parquet(CLEANED_DIR / "ws6_stabilite.parquet", index=False)
    meta = {
        "exclure_suspects": EXCLURE_SUSPECTS,
        "seuils": SEUILS, "min_clients": MIN_CLIENTS, "lift_fort": LIFT_FORT, "conf_min": CONF_MIN,
        "niveau_stabilite": NIVEAU_RETENU,
        "n_commandes": int(paniers_ws6["order_id"].nunique()),
        "n_clients": int(paniers_ws6["user_id"].nunique()),
        "date_min": str(paniers_ws6["order_date"].min().date()),
        "date_max": str(paniers_ws6["order_date"].max().date()),
    }
    (CLEANED_DIR / "ws6_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    context.add_output_metadata({"dossier": str(CLEANED_DIR)})
    return str(CLEANED_DIR)


# ------------------------------------------------------------------ contrôles
@dg.asset_check(asset=regles_ws6, description="Mesures valides : confiance dans ]0, 1], lift > 0, seuils de commandes et de clients respectés.")
def ws6_mesures_valides(regles_ws6: pd.DataFrame) -> dg.AssetCheckResult:
    seuil = regles_ws6["niveau"].map(SEUILS)
    mauvaises = int(((regles_ws6["confiance"] <= 0) | (regles_ws6["confiance"] > 1) | (regles_ws6["lift"] <= 0)
                     | (regles_ws6["n_AB"] < seuil) | (regles_ws6["n_clients"] < MIN_CLIENTS)).sum())
    return dg.AssetCheckResult(passed=mauvaises == 0, metadata={"regles_invalides": mauvaises, "regles": len(regles_ws6)})


@dg.asset_check(asset=lignes_ws6, description="Moins de 5 % de lignes suspectes (DLC dépassée, DDM > 90 j, quantité aberrante ou date incohérente).",
                blocking=False)
def ws6_part_suspects(lignes_ws6: pd.DataFrame) -> dg.AssetCheckResult:
    part = float(lignes_ws6["flag_suspect_ws6"].mean())
    return dg.AssetCheckResult(passed=part < 0.05, severity=dg.AssetCheckSeverity.WARN,
                               metadata={"part_suspects": round(part, 4)})


@dg.asset_check(asset=suspects_ws6, description="Les suspects changent peu le résultat : >= 80 % du top 20 commun à chaque niveau.")
def ws6_suspects_sans_effet(suspects_ws6: pd.DataFrame) -> dg.AssetCheckResult:
    s = suspects_ws6[suspects_ws6["fortes_avec_suspects"] > 0]
    ok = bool((s["pct_top20_commun"] >= 80).all())
    return dg.AssetCheckResult(passed=ok, severity=dg.AssetCheckSeverity.WARN,
                               metadata={"pct_top20_commun": dg.MetadataValue.json(dict(zip(s["niveau"], s["pct_top20_commun"].round(1))))})


@dg.asset_check(asset=stabilite_ws6, description="Au moins 60 % des meilleures règles de la période 1 restent > 1 en période 2.")
def ws6_regles_stables(stabilite_ws6: pd.DataFrame) -> dg.AssetCheckResult:
    pct = float(stabilite_ws6["stable"].mean()) if len(stabilite_ws6) else 0.0
    return dg.AssetCheckResult(passed=pct >= 0.6, severity=dg.AssetCheckSeverity.WARN, metadata={"pct_stables": round(pct * 100, 1)})


WS6_ASSETS = [lignes_ws6, paniers_ws6, regles_ws6, niveaux_ws6, suspects_ws6, stabilite_ws6, ws6_exports]
WS6_CHECKS = [ws6_mesures_valides, ws6_part_suspects, ws6_suspects_sans_effet, ws6_regles_stables]
