"""Streamlit UI — Workstream 6 (Products bought together)."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

WS6_TAB_LABELS = ["Bought together"]
WS6_ABSENT_MSG = (
    "Workstream 6: run the `ws6_produits_ensemble` job in Dagster to create "
    "`ws6_regles.parquet`, `ws6_niveaux.parquet`, `ws6_suspects.parquet` and `ws6_meta.json`."
)
NOMS_NIVEAUX = {"produit": "Product (name)", "concept": "Concept", "categorie": "Category"}
# The pipeline writes these labels in French: translated here for display only.
TYPES_EN = {
    "complément (autre catégorie)": "complement (other category)",
    "même catégorie": "same category",
    "variante (même concept)": "variant (same concept)",
    "catégorie": "category",
}
STATUTS_EN = {
    "confirmée par le concept": "confirmed by concept",
    "concept lié faiblement": "concept weakly linked",
    "variante (même concept)": "variant (same concept)",
    "concept sous les seuils": "concept below thresholds",
}


def has_exports(data_dir: Path) -> bool:
    return (data_dir / "ws6_regles.parquet").exists()


@st.cache_data
def load_ws6(data_dir: Path):
    lire = lambda f: pd.read_parquet(data_dir / f)
    meta = json.loads((data_dir / "ws6_meta.json").read_text(encoding="utf-8"))
    return lire("ws6_regles.parquet"), lire("ws6_niveaux.parquet"), lire("ws6_suspects.parquet"), meta


def _une_ligne_par_paire(r: pd.DataFrame) -> pd.DataFrame:
    """Lift is symmetric: for each pair, keep the direction with the highest confidence."""
    r = r.assign(paire=[tuple(sorted(p)) for p in zip(r["A"], r["B"])])
    return r.sort_values("confiance", ascending=False).drop_duplicates("paire").drop(columns="paire")


def _render_regles(state: dict) -> None:
    regles, niveaux, suspects, meta = state["regles"], state["niveaux"], state["suspects"], state["meta"]
    regles = regles.assign(type=regles["type"].map(TYPES_EN).fillna(regles["type"]),
                           statut_concept=regles["statut_concept"].map(STATUTS_EN).fillna(regles["statut_concept"]))

    st.subheader("Which products are bought together?")
    st.caption(
        f"Sample of {meta['n_clients']:,} customers, {meta['n_commandes']:,} orders "
        f"({meta['date_min']} → {meta['date_max']}). Strong rule: ≥ {meta['seuils']['concept']} orders, "
        f"≥ {meta['min_clients']} customers, lift ≥ {meta['lift_fort']}, confidence ≥ {meta['conf_min']:.0%}. "
        f"Suspicious rows excluded: {'yes' if meta['exclure_suspects'] else 'no'}."
    )

    # 1) Level comparison
    st.markdown("**1. At which level are the associations clearest?**")
    st.dataframe(
        niveaux.assign(niveau=niveaux["niveau"].map(NOMS_NIVEAUX)).rename(columns={
            "niveau": "Level", "elements": "Items", "pct_commandes_2_elements": "% orders with ≥ 2 items",
            "regles": "Rules", "regles_fortes": "Strong rules",
            "pct_commandes_avec_paire_forte": "% orders with a strong pair",
            "lift_median_top20": "Median lift top 20", "confiance_mediane_top20": "Median confidence top 20 (%)",
            "clients_medians_top20": "Median customers top 20"}).round(2),
        hide_index=True, width="stretch")

    # 2) Filters and rules
    st.markdown("**2. The rules**")
    c1, c2, c3, c4 = st.columns(4)
    niveau = c1.selectbox("Level", list(NOMS_NIVEAUX), index=1, format_func=NOMS_NIVEAUX.get, key="ws6_niveau")
    r = regles[regles["niveau"] == niveau]
    lift_max = float(max(1.6, round(float(r["lift"].max()), 1))) if len(r) else 2.0
    lift_min = c2.slider("Minimum lift", 1.0, lift_max, min(1.5, lift_max), 0.1, key="ws6_lift")
    conf_min = c3.slider("Minimum confidence (%)", 0, 100, 10, 5, key="ws6_conf") / 100
    types = sorted(r["type"].dropna().unique())
    types_sel = c4.multiselect("Type", types, default=[t for t in types if t.startswith("complement")] or types, key="ws6_types")
    if niveau == "produit":
        statuts = sorted(r["statut_concept"].dropna().unique())
        statuts_sel = st.multiselect("Status vs. concept", statuts, default=statuts, key="ws6_statut")
        r = r[r["statut_concept"].isin(statuts_sel)]

    f = r[(r["lift"] >= lift_min) & (r["confiance"] >= conf_min) & r["type"].isin(types_sel)]
    # Sorted by number of customers, then confidence: the most useful rules for the PM first
    f = _une_ligne_par_paire(f).sort_values(["n_clients", "confiance"], ascending=False).head(30)
    if f.empty:
        st.info("No rule matches these filters.")
    else:
        cols = ["libelle_A", "libelle_B", "n_AB", "n_clients", "support", "confiance", "lift", "type"]
        if niveau == "produit":
            cols += ["statut_concept"]
        st.dataframe(
            f[cols].assign(support=f["support"] * 100, confiance=f["confiance"] * 100).rename(columns={
                "libelle_A": "If the basket contains", "libelle_B": "Suggest", "n_AB": "Orders",
                "n_clients": "Customers", "support": "Support (%)", "confiance": "Confidence (%)",
                "lift": "Lift", "type": "Type", "statut_concept": "Concept status"}).round(2),
            hide_index=True, width="stretch")
        f = f.assign(regle=f["libelle_A"].astype(str) + " → " + f["libelle_B"].astype(str))
        st.altair_chart(
            alt.Chart(f.head(15)).mark_bar().encode(
                x=alt.X("confiance:Q", title="Confidence", axis=alt.Axis(format="%")), y=alt.Y("regle:N", sort=alt.EncodingSortField("n_clients", order="descending"), title=None),
                tooltip=[alt.Tooltip("regle:N", title="Rule"), alt.Tooltip("confiance:Q", title="Confidence", format=".0%"), alt.Tooltip("n_AB:Q", title="Orders"), alt.Tooltip("n_clients:Q", title="Customers"), alt.Tooltip("lift:Q", title="Lift", format=".2f")]),
            width="stretch")

    # 3) Search: what to show next to…?
    st.markdown("**3. What to show next to…?**")
    choix = sorted(r["libelle_A"].dropna().astype(str).unique())
    if choix:
        a = st.selectbox("Product / concept / category in the basket", choix, key="ws6_recherche")
        reco = r[(r["libelle_A"].astype(str) == a) & (r["lift"] > 1)].nlargest(10, "confiance")
        st.dataframe(reco[["libelle_B", "confiance", "lift", "n_AB", "n_clients"]].assign(confiance=reco["confiance"] * 100)
                     .rename(columns={"libelle_B": "Suggest", "confiance": "Confidence (%)", "lift": "Lift",
                                      "n_AB": "Orders", "n_clients": "Customers"}).round(2),
                     hide_index=True, width="stretch")

    # 4) Data quality (WS6 flags + EAN findings)
    q = meta.get("qualite")
    with st.expander("Data quality: flags and EAN findings"):
        if not q:
            st.info("Re-run the `ws6_exports` asset to get the data quality summary.")
        else:
            st.markdown(f"*{q['lignes']:,} order lines checked. No line is deleted: suspicious lines are kept and flagged "
                        f"({q['pct_suspects']:.1f} % of lines).*")
            st.dataframe(
                pd.DataFrame(q["flags"])[["label", "lignes", "pct", "traitement"]].rename(columns={
                    "label": "Check", "lignes": "Rows", "pct": "% of rows", "traitement": "Treatment"}),
                hide_index=True, width="stretch")
            src = q.get("source_nom", {})
            st.markdown(
                f"- **Same EAN, several spellings**: {q['ean_plusieurs_noms']:,} EAN have more than one name in the orders "
                f"({q['pct_lignes_ean_plusieurs_noms']:.0f} % of rows). The product name is therefore taken from the stock "
                f"snapshots (one name per EAN): {src.get('snapshots', 0):.0f} % of rows.\n"
                f"- **Internal codes** (prefix 2, 000…, non-standard length): {q['codes_internes']:,} codes, "
                f"{q['pct_lignes_codes_internes']:.1f} % of rows. They are reused for different products (e.g. beef and pizza), "
                f"so the name of the order line is kept.\n"
                f"- **Result**: {q['noms_bruts']:,} raw names grouped into {q['produits']:,} products.\n"
                f"- **Effect on the rules**: see the robustness table below. Removing suspicious rows barely changes the top rules."
            )

    # 4) Robustness
    with st.expander("Robustness: rules with and without suspicious rows"):
        st.markdown("*Strong rules with / without suspicious rows (use-by date passed, best-before date > 90 days, outlier quantity, inconsistent name, inconsistent date)*")
        st.dataframe(
            suspects.assign(niveau=suspects["niveau"].map(NOMS_NIVEAUX)).rename(columns={
                "niveau": "Level", "fortes_avec_suspects": "Strong rules (with suspicious)",
                "fortes_sans_suspects": "Strong rules (without suspicious)", "communes": "Common",
                "disparues": "Disappeared", "apparues": "Appeared", "pct_top20_commun": "% top 20 in common",
                "lignes_retirees": "Rows removed", "commandes_retirees": "Orders removed"}).round(1),
            hide_index=True, width="stretch")

    st.download_button("Download all rules (CSV)", regles.to_csv(index=False).encode("utf-8-sig"),
                       "ws6_regles.csv", "text/csv", key="ws6_dl")


def load_state_ws6(data_dir: Path) -> dict | None:
    if not has_exports(data_dir):
        return None
    regles, niveaux, suspects, meta = load_ws6(data_dir)
    return {"regles": regles, "niveaux": niveaux, "suspects": suspects, "meta": meta}


def render_ws6_tabs(tabs: list, state: dict | None) -> None:
    for tab, renderer in zip(tabs, [_render_regles]):
        with tab:
            if state is None:
                st.info(WS6_ABSENT_MSG)
            else:
                renderer(state)
