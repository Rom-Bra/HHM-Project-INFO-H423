"""Interface Streamlit — Workstream 1 (Disponibilité, stocks & qualité des données).

Lit depuis ``Data/Cleaned data/`` les fichiers exportés par ``Workstream1-Availability_propre.ipynb`` :
    - dispo.parquet
    - calendrier.parquet
    - qualite.json
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

WS1_ABSENT_MSG = (
    "Workstream 1 : exporte `dispo.parquet`, `calendrier.parquet` et `qualite.json` "
    "depuis le notebook Workstream 1 pour activer cet onglet."
)
WS1_TAB_LABELS = [
    "📊 Vue d'ensemble",
    "📅 Historique d'un produit",
    "🔍 Manque de stock ou demande faible ?",
    "✅ Qualité des données",
]

# Une couleur par diagnostic, toujours accompagnée de son libellé (légende)
COULEURS = {
    "Stock insuffisant": "#f47230",
    "Demande faible": "#257de0",
    "Vente normale": "#00b894",
    "Pas de stock": "#ec4647",
}
LIBELLES_DIAG = {
    "stock_insuffisant": "Stock insuffisant",
    "demande_faible": "Demande faible",
    "vente_normale": "Vente normale",
    "pas_de_stock": "Pas de stock",
}
LIBELLES_STATUT = {
    "en_vente": "En vente (il reste du stock)",
    "epuise_dans_la_journee": "Épuisé dans la journée",
    "rupture": "Rupture (stock 0 le matin)",
    "pas_de_donnees": "Pas de données ce jour",
}
COULEURS_STATUT = ["#00b894", "#f47230", "#ec4647", "#c4c4c4"]
COULEURS_PROFIL = {"Manque de stock": "#f47230", "Demande faible": "#257de0", "Mixte": "#00b894"}
LIBELLES_PROFIL = {"manque_de_stock": "Manque de stock", "demande_faible": "Demande faible", "mixte": "Mixte"}
JOURS = ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]


def has_exports(dossier: Path) -> bool:
    """Indique si les exports Workstream 1 sont présents sur disque."""
    return (dossier / "dispo.parquet").exists()


@st.cache_data
def charger_ws1(dossier: Path):
    """Charge les données préparées par le notebook Workstream 1."""
    dispo = pd.read_parquet(dossier / "dispo.parquet")
    dispo["snapshot_date"] = pd.to_datetime(dispo["snapshot_date"])
    cal = pd.read_parquet(dossier / "calendrier.parquet")
    cal["jour"] = pd.to_datetime(cal["jour"])
    qualite = json.loads((dossier / "qualite.json").read_text(encoding="utf-8"))
    return dispo, cal, qualite


def profil_par_produit(d: pd.DataFrame) -> pd.DataFrame:
    """Même règle que le notebook : par produit × magasin, part des jours dans chaque diagnostic, puis profil."""
    cle = ["ean_code", "shop_branch"]
    pp = pd.crosstab([d["ean_code"], d["shop_branch"]], d["diagnostic"], normalize="index")
    for col in LIBELLES_DIAG:
        if col not in pp:
            pp[col] = 0.0
    pp["nb_jours"] = d.groupby(cle).size()
    pp = pp[pp["nb_jours"] >= 10]
    pp["profil"] = np.select(
        [pp["stock_insuffisant"] >= 0.5, pp["demande_faible"] >= 0.5],
        ["manque_de_stock", "demande_faible"],
        default="mixte",
    )
    pp["part_jours_douteux"] = d.groupby(cle)["douteux"].mean()
    infos = d.drop_duplicates("ean_code").set_index("ean_code")[["product_name", "category"]]
    return pp.reset_index().join(infos, on="ean_code")


def render_sidebar_ws1(dossier: Path) -> dict | None:
    """Affiche les filtres WS1 dans la barre latérale et retourne les données filtrées."""
    if not has_exports(dossier):
        with st.sidebar:
            st.header("Filtres · WS1 Disponibilité")
            st.info("Exports WS1 (`dispo.parquet`) absents : onglets Disponibilité désactivés.")
        return None

    dispo, cal, qualite = charger_ws1(dossier)
    with st.sidebar:
        st.header("Filtres · WS1 Disponibilité")
        dmin, dmax = dispo["snapshot_date"].min().date(), dispo["snapshot_date"].max().date()
        periode = st.date_input("Période", (dmin, dmax), min_value=dmin, max_value=dmax, key="ws1_periode")
        cats = st.multiselect("Catégories", sorted(dispo["category"].unique()), key="ws1_cats")
        mags = st.multiselect("Magasins", sorted(dispo["shop_branch"].unique()), key="ws1_mags")
        exclure = st.checkbox(
            "Exclure les données douteuses",
            value=False,
            key="ws1_exclure",
            help="Retire les lignes signalées : DLC suspecte, stock discontinu, "
                 "stock extrême, quantités incohérentes.",
        )

    d = dispo
    if isinstance(periode, tuple) and len(periode) == 2:
        d = d[(d["snapshot_date"] >= pd.Timestamp(periode[0])) & (d["snapshot_date"] <= pd.Timestamp(periode[1]))]
    if cats:
        d = d[d["category"].isin(cats)]
    if mags:
        d = d[d["shop_branch"].isin(mags)]
    nb_lignes_filtre = len(d)
    nb_douteux = int(d["douteux"].sum())
    if exclure:
        d = d[~d["douteux"]]
    with st.sidebar:
        st.caption(
            f"[WS1] {len(d):,} lignes produit × magasin × jour affichées · "
            + (f"{nb_douteux:,} lignes douteuses retirées" if exclure else f"dont {nb_douteux:,} douteuses")
        )

    d = d.assign(diag=d["diagnostic"].map(LIBELLES_DIAG))
    return {
        "d": d,
        "cal": cal,
        "qualite": qualite,
        "nb_lignes_filtre": nb_lignes_filtre,
        "nb_douteux": nb_douteux,
    }


def _render_vue_ensemble(state: dict) -> None:
    """Onglet 1 WS1 : indicateurs globaux et évolution hebdomadaire."""
    d = state["d"]
    st.subheader("Comment ça va globalement ?")
    st.caption("Périmètre Workstream 1 — Snapshots quotidiens et disponibilités par catégorie.")
    parts = d["diag"].value_counts(normalize=True)
    jours_ouverts = d["snapshot_date"].nunique()
    k = st.columns(4)
    k[0].metric(
        "Épuisé dans la journée",
        f"{parts.get('Stock insuffisant', 0):.1%}",
        help="Produit-jours où tout le stock a été vendu : la demande dépassait l'offre.",
    )
    k[1].metric(
        "Demande faible",
        f"{parts.get('Demande faible', 0):.1%}",
        help="Produit-jours avec du stock mais aucune vente.",
    )
    k[2].metric(
        "Rupture",
        f"{parts.get('Pas de stock', 0):.1%}",
        help="Stock 0 le matin. Sous-estimé : un produit absent n'a pas de ligne.",
    )
    k[3].metric(
        "Ventes moyennes par jour",
        f"{d['ventes'].sum() / max(jours_ouverts, 1):,.0f}",
        help="Ventes divisées par le nombre de jours avec données (les jours manquants ne comptent pas).",
    )

    st.markdown("**Évolution par semaine** : part des produit-jours dans chaque diagnostic")
    sem = (
        d.groupby([pd.Grouper(key="snapshot_date", freq="W-MON", label="left"), "diag"])
        .size()
        .rename("n")
        .reset_index()
    )
    sem["part"] = sem["n"] / sem.groupby("snapshot_date")["n"].transform("sum")
    echelle = alt.Scale(domain=list(COULEURS), range=list(COULEURS.values()))
    ligne = alt.Chart(sem).mark_line(strokeWidth=2).encode(
        x=alt.X("snapshot_date:T", title=None),
        y=alt.Y("part:Q", title="Part des produit-jours", axis=alt.Axis(format="%")),
        color=alt.Color("diag:N", title=None, scale=echelle, legend=alt.Legend(orient="bottom")),
        tooltip=[
            alt.Tooltip("snapshot_date:T", title="Semaine du", format="%d/%m/%Y"),
            alt.Tooltip("diag:N", title="Diagnostic"),
            alt.Tooltip("part:Q", title="Part", format=".1%"),
        ],
    ).properties(height=280)
    st.altair_chart(ligne, width="stretch")

    st.markdown("**Par catégorie** : où manque-t-on le plus de stock ?")
    pc = d.groupby(["category", "diag"]).size().rename("n").reset_index()
    pc["part"] = pc["n"] / pc.groupby("category")["n"].transform("sum")
    pc["ordre"] = pc["diag"].map({lib: i for i, lib in enumerate(COULEURS)})
    ordre = pc[pc["diag"] == "Stock insuffisant"].sort_values("part", ascending=False)["category"].tolist()
    barres = alt.Chart(pc).mark_bar(stroke="white", strokeWidth=2).encode(
        y=alt.Y("category:N", sort=ordre, title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X("part:Q", stack="normalize", title="Part des produit-jours", axis=alt.Axis(format="%")),
        color=alt.Color("diag:N", title=None, scale=echelle, legend=alt.Legend(orient="bottom")),
        order=alt.Order("ordre:Q"),
        tooltip=[
            alt.Tooltip("category:N", title="Catégorie"),
            alt.Tooltip("diag:N", title="Diagnostic"),
            alt.Tooltip("part:Q", title="Part", format=".1%"),
            alt.Tooltip("n:Q", title="Produit-jours", format=","),
        ],
    ).properties(height=alt.Step(30))
    st.altair_chart(barres, width="stretch")


def _render_historique_produit(state: dict) -> None:
    """Onglet 2 WS1 : suivi jour par jour d'un produit dans un magasin."""
    d, cal = state["d"], state["cal"]
    st.subheader("Qu'est-ce qui était sur l'app, jour par jour ?")
    st.caption("Périmètre Workstream 1 — Historique stock du matin vs ventes par produit et magasin (`shop_branch`).")
    top = d.groupby(["ean_code", "product_name"])["ventes"].sum().sort_values(ascending=False).reset_index()
    if top.empty:
        st.info("Aucun produit pour ces filtres.")
        return

    c1, c2 = st.columns([2, 1])
    choix = c1.selectbox(
        "Produit (classés par ventes)",
        top.index,
        key="ws1_produit",
        format_func=lambda i: f"{top.loc[i, 'product_name']} — {top.loc[i, 'ean_code']}",
    )
    ean = top.loc[choix, "ean_code"]
    mags_prod = d.loc[d["ean_code"] == ean, "shop_branch"].value_counts().index.tolist()
    mag = c2.selectbox("Magasin", mags_prod, key="ws1_magasin_prod")

    h = d[(d["ean_code"] == ean) & (d["shop_branch"] == mag)].set_index("snapshot_date")
    debut_p, fin_p = h.index.min().date(), h.index.max().date()
    fenetre = st.slider(
        "Jours affichés",
        min_value=debut_p,
        max_value=fin_p,
        format="DD/MM/YYYY",
        key="ws1_fenetre",
        value=(max(debut_p, fin_p - pd.Timedelta(days=60)), fin_p),
    )
    h = h[(h.index >= pd.Timestamp(fenetre[0])) & (h.index <= pd.Timestamp(fenetre[1]))]
    jours = cal[(cal["jour"] >= pd.Timestamp(fenetre[0])) & (cal["jour"] <= pd.Timestamp(fenetre[1]))].copy()
    jours = jours.join(h[["stock_debut", "ventes", "statut", "douteux"]], on="jour")
    jours["statut"] = np.where(~jours["donnees_presentes"], "pas_de_donnees", jours["statut"])
    jours = jours[jours["statut"].notna()].copy()     # jours où le produit n'était pas en vente : pas de barre
    jours["Statut"] = jours["statut"].map(LIBELLES_STATUT)
    hauteur_gris = max(jours["stock_debut"].max() * 0.15, 1)
    jours["hauteur"] = np.where(jours["statut"] == "pas_de_donnees", hauteur_gris, jours["stock_debut"])
    jours["alerte"] = np.where(jours["douteux"].fillna(False).astype(bool), "⚠️", "")

    base = alt.Chart(jours).encode(x=alt.X("jour:T", title=None))
    barres = base.mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        y=alt.Y("hauteur:Q", title="Stock du matin (barres) · ventes (◆)"),
        color=alt.Color(
            "Statut:N",
            scale=alt.Scale(domain=list(LIBELLES_STATUT.values()), range=COULEURS_STATUT),
            legend=alt.Legend(orient="bottom", title=None),
        ),
        tooltip=[
            alt.Tooltip("jour:T", title="Jour", format="%a %d/%m/%Y"),
            alt.Tooltip("Statut:N"),
            alt.Tooltip("stock_debut:Q", title="Stock du matin"),
            alt.Tooltip("ventes:Q", title="Ventes"),
            alt.Tooltip("alerte:N", title="Donnée douteuse"),
        ],
    )
    ventes = base.transform_filter("isValid(datum.ventes)").mark_point(
        shape="diamond", filled=True, size=60, color="#191919", stroke="white", strokeWidth=1
    ).encode(
        y="ventes:Q",
        tooltip=[alt.Tooltip("jour:T", title="Jour", format="%a %d/%m/%Y"), alt.Tooltip("ventes:Q", title="Ventes")],
    )
    alertes = base.transform_filter("datum.alerte != ''").mark_text(dy=-8, fontSize=12).encode(
        y="hauteur:Q", text="alerte:N"
    )
    st.altair_chart((barres + ventes + alertes).properties(height=340), width="stretch")

    r = jours["statut"].value_counts()
    st.caption(
        "Barres = stock du matin, colorées selon le statut · ◆ = ventes du jour · "
        f"{len(h)} jours en vente · {int(r.get('epuise_dans_la_journee', 0))} jours épuisés · "
        f"{int(r.get('rupture', 0))} ruptures · {int(r.get('pas_de_donnees', 0))} jours sans données (gris) · "
        "⚠️ = donnée douteuse. Jour sans barre : le produit n'était pas en vente ce jour-là."
    )
    with st.expander("Voir le tableau"):
        st.dataframe(
            jours[["jour", "Statut", "stock_debut", "ventes", "alerte"]].rename(
                columns={"jour": "Jour", "stock_debut": "Stock matin", "ventes": "Ventes", "alerte": "Douteux"}
            ),
            hide_index=True,
            width="stretch",
        )


def _render_diagnostic_produit(state: dict) -> None:
    """Onglet 3 WS1 : diagnostic manque de stock vs demande faible par produit × magasin."""
    d = state["d"]
    st.subheader("Pour chaque produit, dans chaque magasin : manque de stock ou demande faible ?")
    st.caption("Périmètre Workstream 1 — Profilage des couples produit × magasin (≥ 10 jours observés).")
    pp = profil_par_produit(d)
    if pp.empty:
        st.info("Pas assez de données (il faut au moins 10 jours par produit et par magasin).")
        return

    pp["Profil"] = pp["profil"].map(LIBELLES_PROFIL)
    k = st.columns(3)
    for col, prof in zip(k, COULEURS_PROFIL):
        col.metric(
            f"{prof} ({(pp['Profil'] == prof).sum()} produits × magasins)",
            f"{(pp['Profil'] == prof).mean():.0%} des couples",
        )
    nuage = alt.Chart(pp).mark_circle(size=80, opacity=0.85, stroke="white", strokeWidth=1).encode(
        x=alt.X(
            "stock_insuffisant:Q",
            title="Part des jours épuisé dans la journée →",
            axis=alt.Axis(format="%"),
            scale=alt.Scale(domain=[0, 1]),
        ),
        y=alt.Y(
            "demande_faible:Q",
            title="Part des jours sans vente →",
            axis=alt.Axis(format="%"),
            scale=alt.Scale(domain=[0, 1]),
        ),
        color=alt.Color(
            "Profil:N",
            scale=alt.Scale(domain=list(COULEURS_PROFIL), range=list(COULEURS_PROFIL.values())),
            legend=alt.Legend(orient="bottom", title=None),
        ),
        tooltip=[
            alt.Tooltip("product_name:N", title="Produit"),
            alt.Tooltip("shop_branch:N", title="Magasin"),
            alt.Tooltip("category:N", title="Catégorie"),
            alt.Tooltip("Profil:N"),
            alt.Tooltip("nb_jours:Q", title="Jours observés"),
            alt.Tooltip("stock_insuffisant:Q", title="Jours épuisé", format=".0%"),
            alt.Tooltip("demande_faible:Q", title="Jours sans vente", format=".0%"),
        ],
    )
    seuil = alt.Chart(pd.DataFrame({"v": [0.5]}))
    regles = (
        seuil.mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(x="v:Q")
        + seuil.mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(y="v:Q")
    )
    st.altair_chart((nuage + regles).properties(height=420), width="stretch")
    st.caption(
        "Chaque point = un produit dans un magasin (au moins 10 jours observés). À droite de la ligne : épuisé plus d'un "
        "jour sur deux → mettre plus de stock. Au-dessus : aucune vente plus d'un jour sur deux → "
        "réduire le stock ou le prix."
    )
    tableau = (
        pp[[
            "product_name", "shop_branch", "category", "Profil", "nb_jours",
            "stock_insuffisant", "demande_faible", "part_jours_douteux",
        ]]
        .sort_values("stock_insuffisant", ascending=False)
        .rename(columns={
            "product_name": "Produit", "shop_branch": "Magasin", "category": "Catégorie", "nb_jours": "Jours",
            "stock_insuffisant": "Jours épuisé", "demande_faible": "Jours sans vente", "part_jours_douteux": "Jours douteux",
        })
    )
    st.dataframe(
        tableau,
        hide_index=True,
        width="stretch",
        column_config={
            c: st.column_config.ProgressColumn(c, format="percent", min_value=0, max_value=1)
            for c in ["Jours épuisé", "Jours sans vente", "Jours douteux"]
        },
    )
    st.download_button(
        "Télécharger le tableau (CSV)",
        tableau.to_csv(index=False).encode("utf-8"),
        "diagnostic_produits.csv",
        "text/csv",
        key="ws1_dl_diag",
    )


def _render_qualite_donnees(state: dict) -> None:
    """Onglet 4 WS1 : qualité des snapshots et calendrier des données."""
    qualite, cal = state["qualite"], state["cal"]
    nb_douteux, nb_lignes_filtre = state["nb_douteux"], state["nb_lignes_filtre"]

    st.subheader("Peut-on faire confiance aux chiffres ?")
    st.caption("Périmètre Workstream 1 — Audit de qualité des snapshots et réconciliation avec `pickup_point_orders`.")
    v = qualite["validation_pickup"]
    k = st.columns(3)
    k[0].metric(
        "Ventes confirmées par pickup orders",
        f"{v['part_unites_confirmees']:.1%}",
        help="Les ventes des snapshots correspondent aux commandes passées sur l'app.",
    )
    k[1].metric("Lignes lot × jour identiques", f"{v['part_lignes_identiques']:.1%}")
    k[2].metric("Lignes douteuses (filtres actuels)", f"{nb_douteux / max(nb_lignes_filtre, 1):.1%}")

    gauche, droite = st.columns(2)
    with gauche:
        st.markdown("**Problèmes détectés et traitement**")
        pb = pd.DataFrame(qualite["problemes"])
        st.dataframe(
            pb.rename(columns={"probleme": "Problème", "lignes": "Lignes", "traitement": "Traitement"}),
            hide_index=True,
            width="stretch",
        )
    with droite:
        st.markdown("**Effet de la correction des catégories** (nombre de lignes)")
        ef = pd.DataFrame(qualite["effet_categories"])
        ef_long = ef.melt(id_vars="categorie", value_vars=["avant", "apres"], var_name="moment", value_name="lignes")
        ef_long["moment"] = ef_long["moment"].map({"avant": "Avant correction", "apres": "Après correction"})
        st.altair_chart(
            alt.Chart(ef_long).mark_bar(cornerRadiusEnd=4, height=14).encode(
                y=alt.Y("categorie:N", title=None, axis=alt.Axis(labelLimit=200)),
                yOffset=alt.YOffset("moment:N", sort=["Avant correction", "Après correction"]),
                x=alt.X("lignes:Q", title="Lignes"),
                color=alt.Color(
                    "moment:N",
                    scale=alt.Scale(domain=["Avant correction", "Après correction"], range=["#9c9c9c", "#257de0"]),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=[
                    alt.Tooltip("categorie:N", title="Catégorie"),
                    alt.Tooltip("moment:N", title=" "),
                    alt.Tooltip("lignes:Q", title="Lignes", format=","),
                ],
            ).properties(height=alt.Step(16)),
            width="stretch",
        )

    st.markdown("**Calendrier des données** : chaque case = un jour (gris = aucun snapshot)")
    c = cal.copy()
    c["semaine"] = c["jour"] - pd.to_timedelta(c["jour"].dt.dayofweek, unit="D")
    c["jour_semaine"] = c["jour"].dt.dayofweek.map(dict(enumerate(JOURS)))
    c["Données"] = np.where(c["donnees_presentes"], "Présentes", "Absentes")
    tooltip_cal = [
        alt.Tooltip("jour:T", format="%a %d/%m/%Y", title="Jour"),
        alt.Tooltip("Données:N"),
        alt.Tooltip("nb_lignes:Q", title="Lignes", format=","),
    ]
    present = alt.Chart(c[c["donnees_presentes"]]).mark_rect(stroke="white", strokeWidth=1).encode(
        x=alt.X(
            "yearmonthdate(semaine):O",
            title=None,
            axis=alt.Axis(format="%d/%m/%y", labelAngle=0, labelOverlap="greedy"),
        ),
        y=alt.Y("jour_semaine:N", sort=JOURS, title=None),
        color=alt.Color("nb_lignes:Q", title="Lignes ce jour", scale=alt.Scale(scheme="blues")),
        tooltip=tooltip_cal,
    )
    absent = alt.Chart(c[~c["donnees_presentes"]]).mark_rect(color="#c4c4c4", stroke="white", strokeWidth=1).encode(
        x="yearmonthdate(semaine):O", y=alt.Y("jour_semaine:N", sort=JOURS), tooltip=tooltip_cal
    )
    st.altair_chart((present + absent).properties(height=190), width="stretch")
    st.caption(
        f"{int((~cal['donnees_presentes']).sum())} jours sans aucune donnée. Ils ne sont jamais comptés "
        "comme des jours sans vente ni comme des ruptures."
    )


def render_ws1_tabs(tabs: list, state: dict | None) -> None:
    """Rend les 4 onglets Workstream 1 avec garde commune si les exports sont absents."""
    renderers = [
        _render_vue_ensemble,
        _render_historique_produit,
        _render_diagnostic_produit,
        _render_qualite_donnees,
    ]
    for tab, renderer in zip(tabs, renderers):
        with tab:
            if state is None:
                st.info(WS1_ABSENT_MSG)
            else:
                renderer(state)
