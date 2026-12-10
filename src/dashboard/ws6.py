"""Streamlit UI — Workstream 6 (Produits achetés ensemble)."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

WS6_TAB_LABELS = ["🛒 Achetés ensemble"]
WS6_ABSENT_MSG = (
    "Workstream 6 : lance le job `ws6_produits_ensemble` dans Dagster pour créer "
    "`ws6_regles.parquet`, `ws6_niveaux.parquet`, `ws6_suspects.parquet`, `ws6_stabilite.parquet` et `ws6_meta.json`."
)
NOMS_NIVEAUX = {"produit": "Produit (nom)", "concept": "Concept", "categorie": "Catégorie"}


def has_exports(data_dir: Path) -> bool:
    return (data_dir / "ws6_regles.parquet").exists()


@st.cache_data
def load_ws6(data_dir: Path):
    lire = lambda f: pd.read_parquet(data_dir / f)
    meta = json.loads((data_dir / "ws6_meta.json").read_text(encoding="utf-8"))
    return lire("ws6_regles.parquet"), lire("ws6_niveaux.parquet"), lire("ws6_suspects.parquet"), lire("ws6_stabilite.parquet"), meta


def _une_ligne_par_paire(r: pd.DataFrame) -> pd.DataFrame:
    """Le lift est symétrique : on garde, pour chaque paire, le sens où la confiance est la plus forte."""
    r = r.assign(paire=[tuple(sorted(p)) for p in zip(r["A"], r["B"])])
    return r.sort_values("confiance", ascending=False).drop_duplicates("paire").drop(columns="paire")


def _render_regles(state: dict) -> None:
    regles, niveaux, suspects, stabilite, meta = state["regles"], state["niveaux"], state["suspects"], state["stabilite"], state["meta"]

    st.subheader("Quels produits sont achetés ensemble ?")
    st.caption(
        f"Échantillon de {meta['n_clients']:,} clients, {meta['n_commandes']:,} commandes "
        f"({meta['date_min']} → {meta['date_max']}). Règle forte : ≥ {meta['seuils']['concept']} commandes, "
        f"≥ {meta['min_clients']} clients, lift ≥ {meta['lift_fort']}, confiance ≥ {meta['conf_min']:.0%}. "
        f"Lignes suspectes exclues : {'oui' if meta['exclure_suspects'] else 'non'}."
    )

    # 1) Comparaison des niveaux
    st.markdown("**1. À quel niveau les associations sont-elles les plus nettes ?**")
    st.dataframe(
        niveaux.assign(niveau=niveaux["niveau"].map(NOMS_NIVEAUX)).rename(columns={
            "niveau": "Niveau", "elements": "Éléments", "pct_commandes_2_elements": "% commandes ≥ 2 éléments",
            "regles": "Règles", "regles_fortes": "Règles fortes",
            "pct_commandes_avec_paire_forte": "% commandes avec une paire forte",
            "lift_median_top20": "Lift médian top 20", "confiance_mediane_top20": "Confiance médiane top 20 (%)",
            "clients_medians_top20": "Clients médians top 20"}).round(2),
        hide_index=True, width="stretch")

    # 2) Filtres et règles
    st.markdown("**2. Les règles**")
    c1, c2, c3, c4 = st.columns(4)
    niveau = c1.selectbox("Niveau", list(NOMS_NIVEAUX), index=1, format_func=NOMS_NIVEAUX.get, key="ws6_niveau")
    r = regles[regles["niveau"] == niveau]
    lift_max = float(max(1.6, round(float(r["lift"].max()), 1))) if len(r) else 2.0
    lift_min = c2.slider("Lift minimum", 1.0, lift_max, min(1.5, lift_max), 0.1, key="ws6_lift")
    conf_min = c3.slider("Confiance minimum (%)", 0, 100, 10, 5, key="ws6_conf") / 100
    types = sorted(r["type"].dropna().unique())
    types_sel = c4.multiselect("Type", types, default=[t for t in types if t.startswith("complément")] or types, key="ws6_types")
    if niveau == "produit":
        statuts = sorted(r["statut_concept"].dropna().unique())
        statuts_sel = st.multiselect("Statut vis-à-vis du concept", statuts, default=statuts, key="ws6_statut")
        r = r[r["statut_concept"].isin(statuts_sel)]

    f = r[(r["lift"] >= lift_min) & (r["confiance"] >= conf_min) & r["type"].isin(types_sel)]
    # Classées par confiance puis nb de clients : les lifts énormes viennent de produits rares
    f = _une_ligne_par_paire(f).sort_values(["confiance", "n_clients"], ascending=False).head(30)
    if f.empty:
        st.info("Aucune règle avec ces filtres.")
    else:
        cols = ["libelle_A", "libelle_B", "n_AB", "n_clients", "support", "confiance", "lift", "cosine", "type"]
        if niveau == "produit":
            cols += ["statut_concept"]
        st.dataframe(
            f[cols].assign(support=f["support"] * 100, confiance=f["confiance"] * 100).rename(columns={
                "libelle_A": "Si le panier contient", "libelle_B": "Proposer", "n_AB": "Commandes",
                "n_clients": "Clients", "support": "Support (%)", "confiance": "Confiance (%)",
                "lift": "Lift", "cosine": "Cosine", "type": "Type", "statut_concept": "Statut concept"}).round(2),
            hide_index=True, width="stretch")
        f = f.assign(regle=f["libelle_A"].astype(str) + " → " + f["libelle_B"].astype(str))
        st.altair_chart(
            alt.Chart(f.head(15)).mark_bar().encode(
                x=alt.X("confiance:Q", title="Confiance", axis=alt.Axis(format="%")), y=alt.Y("regle:N", sort="-x", title=None),
                tooltip=["regle", alt.Tooltip("confiance:Q", format=".0%"), "n_AB", "n_clients", alt.Tooltip("lift:Q", format=".2f")]),
            width="stretch")

    # 3) Recherche : que proposer à côté de… ?
    st.markdown("**3. Que montrer à côté de… ?**")
    choix = sorted(r["libelle_A"].dropna().astype(str).unique())
    if choix:
        a = st.selectbox("Produit / concept / catégorie dans le panier", choix, key="ws6_recherche")
        reco = r[(r["libelle_A"].astype(str) == a) & (r["lift"] > 1)].nlargest(10, "confiance")
        st.dataframe(reco[["libelle_B", "confiance", "lift", "n_AB", "n_clients"]].assign(confiance=reco["confiance"] * 100)
                     .rename(columns={"libelle_B": "Proposer", "confiance": "Confiance (%)", "lift": "Lift",
                                      "n_AB": "Commandes", "n_clients": "Clients"}).round(2),
                     hide_index=True, width="stretch")

    # 4) Robustesse
    with st.expander("Robustesse : lignes suspectes et stabilité dans le temps"):
        st.markdown("*Règles fortes avec / sans lignes suspectes (DLC dépassée, DDM > 90 j, quantité aberrante, date incohérente)*")
        st.dataframe(suspects.round(1), hide_index=True, width="stretch")
        if len(stabilite):
            st.markdown(f"*Niveau {meta['niveau_stabilite']} : {stabilite['stable'].mean():.0%} des meilleures règles (par confiance) "
                        f"de la période 1 gardent un lift > 1 en période 2*")
            st.dataframe(stabilite.drop(columns="coupure").round(2), hide_index=True, width="stretch")

    st.download_button("Télécharger toutes les règles (CSV)", regles.to_csv(index=False).encode("utf-8-sig"),
                       "ws6_regles.csv", "text/csv", key="ws6_dl")


def load_state_ws6(data_dir: Path) -> dict | None:
    if not has_exports(data_dir):
        return None
    regles, niveaux, suspects, stabilite, meta = load_ws6(data_dir)
    return {"regles": regles, "niveaux": niveaux, "suspects": suspects, "stabilite": stabilite, "meta": meta}


def render_ws6_tabs(tabs: list, state: dict | None) -> None:
    for tab, renderer in zip(tabs, [_render_regles]):
        with tab:
            if state is None:
                st.info(WS6_ABSENT_MSG)
            else:
                renderer(state)
