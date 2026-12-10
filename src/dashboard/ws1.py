"""Streamlit UI — Workstream 1 (Availability, stock & data quality).

Reads from ``Data/Cleaned data/`` the files exported by ``Workstream1-Availability_propre.ipynb``:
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
    "Workstream 1: export `dispo.parquet`, `calendrier.parquet` and `qualite.json` "
    "from the Workstream 1 notebook (or run Dagster) to enable this tab."
)
WS1_TAB_LABELS = [
    "Overview",
    "Product history",
    "Stock shortage or low demand?",
    "Data quality",
]

# One colour per diagnosis, always shown with its label (legend)
COULEURS = {
    "Stock shortage": "#f47230",
    "Low demand": "#257de0",
    "Normal sales": "#00b894",
    "No stock": "#ec4647",
}
LIBELLES_DIAG = {
    "stock_insuffisant": "Stock shortage",
    "demande_faible": "Low demand",
    "vente_normale": "Normal sales",
    "pas_de_stock": "No stock",
}
LIBELLES_STATUT = {
    "en_vente": "On sale (stock left)",
    "epuise_dans_la_journee": "Sold out during the day",
    "rupture": "Out of stock (0 in the morning)",
    "pas_de_donnees": "No data this day",
}
COULEURS_STATUT = ["#00b894", "#f47230", "#ec4647", "#c4c4c4"]
COULEURS_PROFIL = {"Stock shortage": "#f47230", "Low demand": "#257de0", "Mixed": "#00b894"}
LIBELLES_PROFIL = {"manque_de_stock": "Stock shortage", "demande_faible": "Low demand", "mixte": "Mixed"}
JOURS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# The WS1 pipeline writes the quality table in French: translated here for display only.
_EN = {
    "Catégories mal orthographiées": "Misspelled categories",
    "Ventes négatives (corrections de stock)": "Negative sales (stock corrections)",
    "Quantités incohérentes": "Inconsistent quantities",
    "Stock discontinu": "Discontinuous stock",
    "Stocks extrêmes": "Extreme stock",
    "DLC dépassée (ventes réelles, date fausse)": "Use-by date passed (real sales, wrong date)",
    "DDM dépassée de plus de 90 jours (date fausse)": "Best-before date passed by more than 90 days (wrong date)",
    "origin_quantity < stock de début": "origin_quantity < start-of-day stock",
    "Jours sans aucune donnée": "Days without any data",
    "Corrigé": "Corrected",
    "Signalé (ventes = 0)": "Flagged (sales = 0)",
    "Signalé": "Flagged",
    "Signalé (hors douteux)": "Flagged (not counted as doubtful)",
    "Rapport": "Reported",
    "Marqué (jours)": "Marked (days)",
    "catégorie vide (EAN)": "empty category (EAN)",
    "unité ou quantité vide (EAN)": "empty unit or quantity (EAN)",
    "quantité absurde (EAN)": "absurd quantity (EAN)",
    "bio vide (EAN)": "empty organic flag (EAN)",
    "EAN interne (EAN)": "internal EAN (EAN)",
    "Complété avec les snapshots": "Filled from snapshots",
    "Laissé vide + signalé": "Left empty + flagged",
    "Gardé + signalé": "Kept + flagged",
}


def _en(texte):
    """Translate a WS1 quality-table text (also handles 'Réf. produit : …' and '(x% des ventes)')."""
    if not isinstance(texte, str):
        return texte
    t = texte
    if t.startswith("Réf. produit : "):
        return "Product ref.: " + _en(t.removeprefix("Réf. produit : "))
    if t.endswith(" des ventes)") and " (" in t:
        debut, part = t.rsplit(" (", 1)
        return f"{_EN.get(debut, debut)} ({part.replace(' des ventes)', ' of sales)')}"
    return _EN.get(t, t)


def has_exports(dossier: Path) -> bool:
    """Return True if the Workstream 1 exports exist on disk."""
    return (dossier / "dispo.parquet").exists()


@st.cache_data
def charger_ws1(dossier: Path):
    """Load the data prepared by Workstream 1."""
    dispo = pd.read_parquet(dossier / "dispo.parquet")
    dispo["snapshot_date"] = pd.to_datetime(dispo["snapshot_date"])
    cal = pd.read_parquet(dossier / "calendrier.parquet")
    cal["jour"] = pd.to_datetime(cal["jour"])
    qualite = json.loads((dossier / "qualite.json").read_text(encoding="utf-8"))
    return dispo, cal, qualite


def profil_par_produit(d: pd.DataFrame) -> pd.DataFrame:
    """Same rule as the notebook: per product × store, share of days in each diagnosis, then profile."""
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
    """Render the WS1 sidebar filters and return the filtered data."""
    if not has_exports(dossier):
        with st.sidebar:
            st.header("Filters · WS1 Availability")
            st.info("WS1 exports (`dispo.parquet`) missing: Availability tabs disabled.")
        return None

    dispo, cal, qualite = charger_ws1(dossier)
    with st.sidebar:
        st.header("Filters · WS1 Availability")
        dmin, dmax = dispo["snapshot_date"].min().date(), dispo["snapshot_date"].max().date()
        periode = st.date_input("Period", (dmin, dmax), min_value=dmin, max_value=dmax, key="ws1_periode")
        cats = st.multiselect("Categories", sorted(dispo["category"].unique()), key="ws1_cats")
        mags = st.multiselect("Stores", sorted(dispo["shop_branch"].unique()), key="ws1_mags")
        exclure = st.checkbox(
            "Exclude doubtful data",
            value=False,
            key="ws1_exclure",
            help="Removes flagged rows: suspicious expiry date, discontinuous stock, "
                 "extreme stock, inconsistent quantities.",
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
            f"[WS1] {len(d):,} product × store × day rows shown · "
            + (f"{nb_douteux:,} doubtful rows removed" if exclure else f"incl. {nb_douteux:,} doubtful")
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
    """WS1 tab 1: global indicators and weekly trend."""
    d = state["d"]
    st.subheader("How are things going overall?")
    st.caption("Workstream 1 scope — daily snapshots and availability by category.")
    parts = d["diag"].value_counts(normalize=True)
    jours_ouverts = d["snapshot_date"].nunique()
    k = st.columns(4)
    k[0].metric(
        "Sold out during the day",
        f"{parts.get('Stock shortage', 0):.1%}",
        help="Product-days where all stock was sold: demand exceeded supply.",
    )
    k[1].metric(
        "Low demand",
        f"{parts.get('Low demand', 0):.1%}",
        help="Product-days with stock but no sales.",
    )
    k[2].metric(
        "Out of stock",
        f"{parts.get('No stock', 0):.1%}",
        help="Stock 0 in the morning. Underestimated: a missing product has no row.",
    )
    k[3].metric(
        "Average sales per day",
        f"{d['ventes'].sum() / max(jours_ouverts, 1):,.0f}",
        help="Sales divided by the number of days with data (missing days are not counted).",
    )

    st.markdown("**Weekly trend**: share of product-days in each diagnosis")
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
        y=alt.Y("part:Q", title="Share of product-days", axis=alt.Axis(format="%")),
        color=alt.Color("diag:N", title=None, scale=echelle, legend=alt.Legend(orient="bottom")),
        tooltip=[
            alt.Tooltip("snapshot_date:T", title="Week of", format="%d/%m/%Y"),
            alt.Tooltip("diag:N", title="Diagnosis"),
            alt.Tooltip("part:Q", title="Share", format=".1%"),
        ],
    ).properties(height=280)
    st.altair_chart(ligne, width="stretch")

    st.markdown("**By category**: where is stock most often short?")
    pc = d.groupby(["category", "diag"]).size().rename("n").reset_index()
    pc["part"] = pc["n"] / pc.groupby("category")["n"].transform("sum")
    pc["ordre"] = pc["diag"].map({lib: i for i, lib in enumerate(COULEURS)})
    ordre = pc[pc["diag"] == "Stock shortage"].sort_values("part", ascending=False)["category"].tolist()
    barres = alt.Chart(pc).mark_bar(stroke="white", strokeWidth=2).encode(
        y=alt.Y("category:N", sort=ordre, title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X("part:Q", stack="normalize", title="Share of product-days", axis=alt.Axis(format="%")),
        color=alt.Color("diag:N", title=None, scale=echelle, legend=alt.Legend(orient="bottom")),
        order=alt.Order("ordre:Q"),
        tooltip=[
            alt.Tooltip("category:N", title="Category"),
            alt.Tooltip("diag:N", title="Diagnosis"),
            alt.Tooltip("part:Q", title="Share", format=".1%"),
            alt.Tooltip("n:Q", title="Product-days", format=","),
        ],
    ).properties(height=alt.Step(30))
    st.altair_chart(barres, width="stretch")


def _render_historique_produit(state: dict) -> None:
    """WS1 tab 2: day-by-day history of a product in a store."""
    d, cal = state["d"], state["cal"]
    st.subheader("What was on the app, day by day?")
    st.caption("Workstream 1 scope — morning stock vs sales history per product and store (`shop_branch`).")
    top = d.groupby(["ean_code", "product_name"])["ventes"].sum().sort_values(ascending=False).reset_index()
    if top.empty:
        st.info("No product for these filters.")
        return

    c1, c2 = st.columns([2, 1])
    choix = c1.selectbox(
        "Product (sorted by sales)",
        top.index,
        key="ws1_produit",
        format_func=lambda i: f"{top.loc[i, 'product_name']} — {top.loc[i, 'ean_code']}",
    )
    ean = top.loc[choix, "ean_code"]
    mags_prod = d.loc[d["ean_code"] == ean, "shop_branch"].value_counts().index.tolist()
    mag = c2.selectbox("Store", mags_prod, key="ws1_magasin_prod")

    h = d[(d["ean_code"] == ean) & (d["shop_branch"] == mag)].set_index("snapshot_date")
    debut_p, fin_p = h.index.min().date(), h.index.max().date()
    fenetre = st.slider(
        "Days shown",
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
    jours["Status"] = jours["statut"].map(LIBELLES_STATUT)
    hauteur_gris = max(jours["stock_debut"].max() * 0.15, 1)
    jours["hauteur"] = np.where(jours["statut"] == "pas_de_donnees", hauteur_gris, jours["stock_debut"])
    jours["alerte"] = np.where(jours["douteux"].fillna(False).astype(bool), "!", "")

    base = alt.Chart(jours).encode(x=alt.X("jour:T", title=None))
    barres = base.mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        y=alt.Y("hauteur:Q", title="Morning stock (bars) · sales (◆)"),
        color=alt.Color(
            "Status:N",
            scale=alt.Scale(domain=list(LIBELLES_STATUT.values()), range=COULEURS_STATUT),
            legend=alt.Legend(orient="bottom", title=None),
        ),
        tooltip=[
            alt.Tooltip("jour:T", title="Day", format="%a %d/%m/%Y"),
            alt.Tooltip("Status:N"),
            alt.Tooltip("stock_debut:Q", title="Morning stock"),
            alt.Tooltip("ventes:Q", title="Sales"),
            alt.Tooltip("alerte:N", title="Doubtful data"),
        ],
    )
    ventes = base.transform_filter("isValid(datum.ventes)").mark_point(
        shape="diamond", filled=True, size=60, color="#191919", stroke="white", strokeWidth=1
    ).encode(
        y="ventes:Q",
        tooltip=[alt.Tooltip("jour:T", title="Day", format="%a %d/%m/%Y"), alt.Tooltip("ventes:Q", title="Sales")],
    )
    alertes = base.transform_filter("datum.alerte != ''").mark_text(dy=-8, fontSize=12).encode(
        y="hauteur:Q", text="alerte:N"
    )
    st.altair_chart((barres + ventes + alertes).properties(height=340), width="stretch")

    r = jours["statut"].value_counts()
    st.caption(
        "Bars = morning stock, coloured by status · ◆ = sales of the day · "
        f"{len(h)} days on sale · {int(r.get('epuise_dans_la_journee', 0))} days sold out · "
        f"{int(r.get('rupture', 0))} out-of-stock days · {int(r.get('pas_de_donnees', 0))} days without data (grey) · "
        "! = doubtful data. Day without a bar: the product was not on sale that day."
    )
    with st.expander("Show table"):
        st.dataframe(
            jours[["jour", "Status", "stock_debut", "ventes", "alerte"]].rename(
                columns={"jour": "Day", "stock_debut": "Morning stock", "ventes": "Sales", "alerte": "Doubtful"}
            ),
            hide_index=True,
            width="stretch",
        )


def _render_diagnostic_produit(state: dict) -> None:
    """WS1 tab 3: stock shortage vs low demand diagnosis per product × store."""
    d = state["d"]
    st.subheader("For each product, in each store: stock shortage or low demand?")
    st.caption("Workstream 1 scope — profiling of product × store pairs (≥ 10 observed days).")
    pp = profil_par_produit(d)
    if pp.empty:
        st.info("Not enough data (at least 10 days per product and store are needed).")
        return

    pp["Profile"] = pp["profil"].map(LIBELLES_PROFIL)
    k = st.columns(3)
    for col, prof in zip(k, COULEURS_PROFIL):
        col.metric(
            f"{prof} ({(pp['Profile'] == prof).sum()} products × stores)",
            f"{(pp['Profile'] == prof).mean():.0%} of pairs",
        )
    nuage = alt.Chart(pp).mark_circle(size=80, opacity=0.85, stroke="white", strokeWidth=1).encode(
        x=alt.X(
            "stock_insuffisant:Q",
            title="Share of days sold out during the day →",
            axis=alt.Axis(format="%"),
            scale=alt.Scale(domain=[0, 1]),
        ),
        y=alt.Y(
            "demande_faible:Q",
            title="Share of days without sales →",
            axis=alt.Axis(format="%"),
            scale=alt.Scale(domain=[0, 1]),
        ),
        color=alt.Color(
            "Profile:N",
            scale=alt.Scale(domain=list(COULEURS_PROFIL), range=list(COULEURS_PROFIL.values())),
            legend=alt.Legend(orient="bottom", title=None),
        ),
        tooltip=[
            alt.Tooltip("product_name:N", title="Product"),
            alt.Tooltip("shop_branch:N", title="Store"),
            alt.Tooltip("category:N", title="Category"),
            alt.Tooltip("Profile:N"),
            alt.Tooltip("nb_jours:Q", title="Observed days"),
            alt.Tooltip("stock_insuffisant:Q", title="Days sold out", format=".0%"),
            alt.Tooltip("demande_faible:Q", title="Days without sales", format=".0%"),
        ],
    )
    seuil = alt.Chart(pd.DataFrame({"v": [0.5]}))
    regles = (
        seuil.mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(x="v:Q")
        + seuil.mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(y="v:Q")
    )
    st.altair_chart((nuage + regles).properties(height=420), width="stretch")
    st.caption(
        "Each dot = one product in one store (at least 10 observed days). Right of the line: sold out more than "
        "one day in two → add more stock. Above the line: no sales more than one day in two → "
        "reduce stock or price."
    )
    tableau = (
        pp[[
            "product_name", "shop_branch", "category", "Profile", "nb_jours",
            "stock_insuffisant", "demande_faible", "part_jours_douteux",
        ]]
        .sort_values("stock_insuffisant", ascending=False)
        .rename(columns={
            "product_name": "Product", "shop_branch": "Store", "category": "Category", "nb_jours": "Days",
            "stock_insuffisant": "Days sold out", "demande_faible": "Days without sales", "part_jours_douteux": "Doubtful days",
        })
    )
    st.dataframe(
        tableau,
        hide_index=True,
        width="stretch",
        column_config={
            c: st.column_config.ProgressColumn(c, format="percent", min_value=0, max_value=1)
            for c in ["Days sold out", "Days without sales", "Doubtful days"]
        },
    )
    st.download_button(
        "Download table (CSV)",
        tableau.to_csv(index=False).encode("utf-8"),
        "diagnostic_produits.csv",
        "text/csv",
        key="ws1_dl_diag",
    )


def _render_qualite_donnees(state: dict) -> None:
    """WS1 tab 4: snapshot quality and data calendar."""
    qualite, cal = state["qualite"], state["cal"]
    nb_douteux, nb_lignes_filtre = state["nb_douteux"], state["nb_lignes_filtre"]

    st.subheader("Can we trust the numbers?")
    st.caption("Workstream 1 scope — snapshot quality audit and reconciliation with `pickup_point_orders`.")
    v = qualite["validation_pickup"]
    k = st.columns(3)
    k[0].metric(
        "Sales confirmed by pickup orders",
        f"{v['part_unites_confirmees']:.1%}",
        help="Snapshot sales match the orders placed on the app.",
    )
    k[1].metric("Identical batch × day rows", f"{v['part_lignes_identiques']:.1%}")
    k[2].metric("Doubtful rows (current filters)", f"{nb_douteux / max(nb_lignes_filtre, 1):.1%}")

    gauche, droite = st.columns(2)
    with gauche:
        st.markdown("**Detected issues and handling**")
        pb = pd.DataFrame(qualite["problemes"])
        pb["probleme"], pb["traitement"] = pb["probleme"].map(_en), pb["traitement"].map(_en)
        st.dataframe(
            pb.rename(columns={"probleme": "Issue", "lignes": "Rows", "traitement": "Handling"}),
            hide_index=True,
            width="stretch",
        )
    with droite:
        st.markdown("**Effect of the category correction** (number of rows)")
        ef = pd.DataFrame(qualite["effet_categories"])
        ef_long = ef.melt(id_vars="categorie", value_vars=["avant", "apres"], var_name="moment", value_name="lignes")
        ef_long["moment"] = ef_long["moment"].map({"avant": "Before correction", "apres": "After correction"})
        st.altair_chart(
            alt.Chart(ef_long).mark_bar(cornerRadiusEnd=4, height=14).encode(
                y=alt.Y("categorie:N", title=None, axis=alt.Axis(labelLimit=200)),
                yOffset=alt.YOffset("moment:N", sort=["Before correction", "After correction"]),
                x=alt.X("lignes:Q", title="Rows"),
                color=alt.Color(
                    "moment:N",
                    scale=alt.Scale(domain=["Before correction", "After correction"], range=["#9c9c9c", "#257de0"]),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=[
                    alt.Tooltip("categorie:N", title="Category"),
                    alt.Tooltip("moment:N", title=" "),
                    alt.Tooltip("lignes:Q", title="Rows", format=","),
                ],
            ).properties(height=alt.Step(16)),
            width="stretch",
        )

    st.markdown("**Data calendar**: each cell = one day (grey = no snapshot)")
    c = cal.copy()
    c["semaine"] = c["jour"] - pd.to_timedelta(c["jour"].dt.dayofweek, unit="D")
    c["jour_semaine"] = c["jour"].dt.dayofweek.map(dict(enumerate(JOURS)))
    c["Data"] = np.where(c["donnees_presentes"], "Present", "Missing")
    tooltip_cal = [
        alt.Tooltip("jour:T", format="%a %d/%m/%Y", title="Day"),
        alt.Tooltip("Data:N"),
        alt.Tooltip("nb_lignes:Q", title="Rows", format=","),
    ]
    present = alt.Chart(c[c["donnees_presentes"]]).mark_rect(stroke="white", strokeWidth=1).encode(
        x=alt.X(
            "yearmonthdate(semaine):O",
            title=None,
            axis=alt.Axis(format="%d/%m/%y", labelAngle=0, labelOverlap="greedy"),
        ),
        y=alt.Y("jour_semaine:N", sort=JOURS, title=None),
        color=alt.Color("nb_lignes:Q", title="Rows this day", scale=alt.Scale(scheme="blues")),
        tooltip=tooltip_cal,
    )
    absent = alt.Chart(c[~c["donnees_presentes"]]).mark_rect(color="#c4c4c4", stroke="white", strokeWidth=1).encode(
        x="yearmonthdate(semaine):O", y=alt.Y("jour_semaine:N", sort=JOURS), tooltip=tooltip_cal
    )
    st.altair_chart((present + absent).properties(height=190), width="stretch")
    st.caption(
        f"{int((~cal['donnees_presentes']).sum())} days without any data. They are never counted "
        "as days without sales or as out-of-stock days."
    )


def render_ws1_tabs(tabs: list, state: dict | None) -> None:
    """Render the 4 Workstream 1 tabs, with a shared guard when exports are missing."""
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
