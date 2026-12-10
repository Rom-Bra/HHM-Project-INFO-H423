"""Streamlit UI — Workstream 5 (Customer segmentation, churn risk, next purchase & pickup points)."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

WS5_ABSENT_MSG = (
    "Workstream 5: export `ws5_clients.parquet`, `ws5_regles.parquet`, `ws5_pickup_points.parquet`, "
    "and `ws5_meta.json` from `Workstream5-CustomerBehaviour.ipynb` to enable this tab."
)
WS5_TAB_LABELS = [
    "👥 Customers & Churn",
    "📍 Pickup Points",
]

SEGMENT_COLORS = {
    "Champions / Big Baskets": "#00b894",
    "Regular Small Baskets": "#257de0",
    "Loyal Big Baskets": "#0984e3",
    "Dormant Occasional": "#f47230",
    "One-Time / Trial Buyers": "#ec4647",
}
CHURN_COLORS = {
    "Loyal Active": "#00b894",
    "High-Risk Active": "#f47230",
    "Inactive (>window)": "#ec4647",
    "Inactive (>60d)": "#ec4647",
}


def has_exports(data_dir: Path) -> bool:
    """Return True if WS5 parquet outputs exist on disk."""
    return (data_dir / "ws5_clients.parquet").exists()


@st.cache_data
def load_ws5(data_dir: Path):
    """Load precomputed WS5 exports from `Data/Cleaned data/`."""
    clients = pd.read_parquet(data_dir / "ws5_clients.parquet")
    rules = pd.read_parquet(data_dir / "ws5_regles.parquet")
    pp = pd.read_parquet(data_dir / "ws5_pickup_points.parquet")
    meta = json.loads((data_dir / "ws5_meta.json").read_text(encoding="utf-8"))
    return clients, rules, pp, meta


def render_sidebar_ws5(data_dir: Path) -> dict | None:
    """Render WS5 sidebar filters and return filtered customer state."""
    if not has_exports(data_dir):
        with st.sidebar:
            st.divider()
            st.header("Filters · WS5 Customers")
            st.info("WS5 exports (`ws5_clients.parquet`) missing: Customer tabs disabled.")
        return None

    clients_ws5, rules_ws5, pp_ws5, meta_ws5 = load_ws5(data_dir)
    with st.sidebar:
        st.divider()
        st.header("Filters · WS5 Customers")
        segs_sel = st.multiselect(
            "Segments (K-Means)", sorted(clients_ws5["segment"].dropna().unique()), key="ws5_segs"
        )
        statuses_sel = st.multiselect(
            "Activity status", sorted(clients_ws5["activity_status"].dropna().unique()), key="ws5_statuts"
        )
        pp_sel = st.multiselect(
            "Main pickup point",
            sorted(clients_ws5["main_pickup_point"].dropna().unique()),
            key="ws5_pp",
        )
        exclude_outliers = st.checkbox("Exclude DBSCAN outliers", value=False, key="ws5_outliers")
        exclude_invalid_ean = st.checkbox(
            "Exclude customers >25% invalid EAN",
            value=False,
            key="ws5_bidon",
            help="Filter out customers heavily exposed to internal/bulk PLU codes (`flag_invalid_ean`).",
        )

    cf = clients_ws5.copy()
    if segs_sel:
        cf = cf[cf["segment"].isin(segs_sel)]
    if statuses_sel:
        cf = cf[cf["activity_status"].isin(statuses_sel)]
    if pp_sel:
        cf = cf[cf["main_pickup_point"].isin(pp_sel)]
    if exclude_outliers and "is_dbscan_outlier" in cf.columns:
        cf = cf[~cf["is_dbscan_outlier"].fillna(False)]
    if exclude_invalid_ean and "invalid_ean_share" in cf.columns:
        cf = cf[cf["invalid_ean_share"].fillna(0) <= 0.25]

    with st.sidebar:
        st.caption(f"[WS5] {len(cf):,} / {len(clients_ws5):,} customers shown (`customer_orders` sample)")

    return {
        "clients": clients_ws5,
        "cf": cf,
        "rules": rules_ws5,
        "pp": pp_ws5,
        "meta": meta_ws5,
    }


def _render_customers_churn(state: dict) -> None:
    clients_ws5, cf = state["clients"], state["cf"]
    rules_ws5, meta_ws5 = state["rules"], state["meta"]

    ws1_source = meta_ws5.get("ws1_source")
    ws1_suffix = f" · Category source: {ws1_source}" if ws1_source else ""
    st.subheader("K-Means Segmentation, Churn Risk & Next Purchase")
    st.caption(
        f"Workstream 5{ws1_suffix} · `customer_orders` cohort: "
        f"{meta_ws5.get('n_customers', len(clients_ws5)):,} customers · "
        f"{meta_ws5.get('n_orders', 0):,} orders · Europe/Brussels "
        f"{meta_ws5.get('date_min', '?')} → {meta_ws5.get('date_max', '?')} "
        "(see Pickup Points tab for full app volume reconciliation)."
    )
    if cf.empty:
        st.info("No customers match the selected filters.")
        return

    k = st.columns(4)
    n_out = int(cf["is_dbscan_outlier"].fillna(False).sum()) if "is_dbscan_outlier" in cf else 0
    k[0].metric("Customers shown", f"{len(cf):,}", help=f"Includes {n_out} DBSCAN extreme-profile outliers.")
    k[1].metric("Average basket", f"{cf['avg_basket_eur'].mean():.2f} €")
    k[2].metric("Inactive (>moving window)", f"{cf['activity_status'].str.startswith('Inactive').mean():.1%}")
    n_risk = int((cf["activity_status"] == "High-Risk Active").sum())
    k[3].metric("High-Risk Active", f"{n_risk:,} ({n_risk / len(cf):.1%})")

    seg_info = meta_ws5.get("segmentation", {})
    st.caption(
        f"K-Means clustering (k={seg_info.get('k', 4)}, Silhouette={seg_info.get('silhouette', 0):.3f}, "
        f"SSE={seg_info.get('sse', 0):,.0f}) + DBSCAN outlier check "
        f"({seg_info.get('n_dbscan_outliers', 0)} atypical customers retained)."
    )

    col_seg, col_churn = st.columns(2)
    with col_seg:
        st.markdown("**RFM Map: Recency vs Total Revenue**")
        seg_domain = [s for s in SEGMENT_COLORS if s in cf["segment"].unique()]
        seg_scale = alt.Scale(domain=seg_domain, range=[SEGMENT_COLORS[s] for s in seg_domain])
        rfm_scatter = alt.Chart(cf).mark_circle(size=55, opacity=0.75).encode(
            x=alt.X("recency_days:Q", title="Recency (days since last order)"),
            y=alt.Y("total_revenue_eur:Q", title="Total customer revenue (€)"),
            color=alt.Color("segment:N", title="Segment", scale=seg_scale, legend=alt.Legend(orient="bottom")),
            tooltip=[
                alt.Tooltip("user_id:N", title="Customer"),
                alt.Tooltip("segment:N", title="Segment"),
                alt.Tooltip("n_orders:Q", title="Orders"),
                alt.Tooltip("total_revenue_eur:Q", title="Revenue (€)", format=".2f"),
                alt.Tooltip("recency_days:Q", title="Recency (d)"),
                alt.Tooltip("churn_window_days:Q", title="Moving window (d)"),
                alt.Tooltip("churn_prob:Q", title="Churn prob.", format=".1%"),
                alt.Tooltip("main_pickup_point:N", title="Pickup point"),
            ],
        ).properties(height=320)
        st.altair_chart(rfm_scatter, width="stretch")

        seg_profiles = (
            cf.groupby("segment", as_index=False)
            .agg(
                Customers=("user_id", "count"),
                Avg_recency=("recency_days", "mean"),
                Avg_orders=("n_orders", "mean"),
                Avg_revenue=("total_revenue_eur", "mean"),
                Bio_share=("bio_share", "mean"),
            )
            .sort_values("Avg_revenue", ascending=False)
        )
        st.dataframe(
            seg_profiles.rename(columns={
                "segment": "Segment",
                "Avg_recency": "Avg recency (d)",
                "Avg_orders": "Avg orders",
                "Avg_revenue": "Avg revenue (€)",
                "Bio_share": "Bio share",
            }),
            hide_index=True,
            width="stretch",
            column_config={"Bio share": st.column_config.ProgressColumn("Bio share", format="percent", min_value=0, max_value=1)},
        )

    with col_churn:
        st.markdown("**Activity Status & Moving-Window Churn Benchmark**")
        stat_df = cf["activity_status"].value_counts().rename_axis("Status").reset_index(name="Customers")
        ch_domain = [s for s in CHURN_COLORS if s in stat_df["Status"].values]
        ch_scale = alt.Scale(domain=ch_domain, range=[CHURN_COLORS[s] for s in ch_domain])
        bar_ch = alt.Chart(stat_df).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("Customers:Q", title="Customers"),
            y=alt.Y("Status:N", sort=ch_domain, title=None),
            color=alt.Color("Status:N", scale=ch_scale, legend=None),
            tooltip=[alt.Tooltip("Status:N"), alt.Tooltip("Customers:Q", format=",")],
        ).properties(height=160)
        st.altair_chart(bar_ch, width="stretch")

        cv_df = pd.DataFrame(meta_ws5.get("churn_cv", []))
        if not cv_df.empty:
            st.markdown("*Stratified 5-fold CV (uncensored adaptive 21–90d horizon)*")
            st.dataframe(
                cv_df.rename(columns={
                    "model": "Model",
                    "accuracy_mean": "Accuracy",
                    "precision_mean": "Precision",
                    "recall_mean": "Recall",
                    "f1_mean": "F1 mean",
                    "f1_std": "F1 std",
                }),
                hide_index=True,
                width="stretch",
            )
        coh_df = pd.DataFrame(meta_ws5.get("churn_coherence", []))
        if not coh_df.empty:
            with st.expander("Rolling Historical Coherence: Fixed 60d vs. Moving Window (21–90d)"):
                st.dataframe(
                    coh_df[[
                        "cutoff_date", "mode", "split", "median_window_days",
                        "realized_churn_rate", "predicted_churn_rate", "f1", "false_inactive_rate",
                    ]].rename(columns={
                        "cutoff_date": "Cutoff",
                        "mode": "Rule",
                        "split": "Evaluation",
                        "median_window_days": "Median win (d)",
                        "realized_churn_rate": "Realized churn",
                        "predicted_churn_rate": "Predicted churn",
                        "f1": "F1",
                        "false_inactive_rate": "False inactive rate",
                    }),
                    hide_index=True,
                    width="stretch",
                )
        if meta_ws5.get("churn_tree_rules"):
            with st.expander("Interpretable Decision Tree Rules (Churn)"):
                st.code(meta_ws5["churn_tree_rules"], language="text")

    st.divider()
    st.markdown("**Next-Purchase Recommendation (WS5 + WS6) & Segment Cross-Sell Rules**")
    st.caption(
        "Hybrid recommendations combine WS5 Random Forest repeat probabilities with WS6 canonical concept rules (`regles_ws6`), "
        "cross-checked against recent WS1 stock availability (`dispo.parquet`). Pure product/concept rules live in the WS6 tab."
    )
    col_next, col_rules = st.columns([1, 1.3])
    with col_next:
        eval_next = pd.DataFrame(meta_ws5.get("next_purchase_eval", []))
        if not eval_next.empty:
            st.markdown("*30-day temporal holdout evaluation (Top-5)*")
            st.dataframe(eval_next.rename(columns={"model": "Model"}), hide_index=True, width="stretch")
        avail_raw = meta_ws5.get("concept_availability", [])
        if avail_raw:
            avail_df = pd.DataFrame(avail_raw).sort_values("in_stock_rate", ascending=True)
            with st.expander("WS1 Stock Availability by Concept (last 30d)"):
                st.dataframe(
                    avail_df.rename(columns={
                        "concept": "Concept",
                        "avail_obs": "Store-days",
                        "in_stock_rate": "In-stock rate",
                        "stock_insuffisant_share": "Stock insuffisant share",
                        "availability_status": "WS1 Status",
                    }),
                    hide_index=True,
                    width="stretch",
                )
        top_raw = meta_ws5.get("top_concepts", {})
        if isinstance(top_raw, dict) and top_raw:
            top_concepts = pd.DataFrame(
                [{"Product concept": k, "Occurrences": int(v)} for k, v in top_raw.items()]
            )
            with st.expander("Top product concepts in cohort"):
                st.dataframe(top_concepts.head(15), hide_index=True, width="stretch")

    with col_rules:
        if not rules_ws5.empty:
            lift_min = st.slider(
                "Minimum FP-Growth rule lift",
                min_value=1.0,
                max_value=float(max(1.5, round(float(rules_ws5["lift"].max()), 1))),
                value=min(1.5, float(rules_ws5["lift"].max())),
                step=0.1,
                key="ws5_lift_min",
            )
            rules_filt = rules_ws5[rules_ws5["lift"] >= lift_min].sort_values("lift", ascending=False).head(30)
            cols_r = [
                c for c in ["antecedents_str", "consequents_str", "support", "confidence", "lift", "cosine_is", "jaccard"]
                if c in rules_filt.columns
            ]
            st.dataframe(
                rules_filt[cols_r].rename(columns={
                    "antecedents_str": "Antecedent (basket / context)",
                    "consequents_str": "Consequent (recommendation)",
                    "support": "Support",
                    "confidence": "Confidence",
                    "lift": "Lift",
                    "cosine_is": "Cosine (IS)",
                    "jaccard": "Jaccard",
                }),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("No association rules exported.")

    st.divider()
    st.markdown("**Customer Action Card & Next-Purchase Recommendations**")
    client_id = st.selectbox("Select customer (`user_id`)", cf["user_id"].tolist(), key="ws5_client_id")
    row = cf.loc[cf["user_id"] == client_id].iloc[0]
    c_info = st.columns(5)
    c_info[0].metric("Segment", row["segment"])
    c_info[1].metric(
        "Churn status",
        row["activity_status"],
        f"p={row['churn_prob']:.1%} · rec {int(row['recency_days'])}d / win {int(row['churn_window_days'])}d",
    )
    c_info[2].metric("Orders / Revenue", f"{int(row['n_orders'])} · {row['total_revenue_eur']:.0f} €")
    c_info[3].metric("Pickup point", str(row["main_pickup_point"]), f"{int(row['n_source_branches'])} source stores")
    c_info[4].metric("Bio / Invalid EAN", f"{row['bio_share']:.0%} bio", f"{row['invalid_ean_share']:.1%} invalid EAN")
    st.info(
        f"**Top-5 Random Forest (repeat)** : {row['next_purchases_rf']}  \n"
        f"**Top-5 Hybrid (RF + WS6 Concept Rules)** : {row['next_purchases_hybrid']}  \n"
        f"**WS6 Concept Cross-Sell** : {row['cross_sell_fp']}"
    )
    if "next_purchases_availability" in row.index and pd.notna(row["next_purchases_availability"]):
        avail_msg = f"**WS1 Stock Availability (Hybrid Top-5)** : {row['next_purchases_availability']}"
        if bool(row.get("hybrid_stock_alert", False)):
            st.warning(avail_msg)
        else:
            st.success(avail_msg)

    with st.expander("View filtered customer table"):
        st.dataframe(cf, hide_index=True, width="stretch")
        st.download_button(
            "Download filtered customers (CSV)",
            cf.to_csv(index=False).encode("utf-8"),
            "ws5_customers_filtered.csv",
            "text/csv",
            key="ws5_dl_clients",
        )


def _render_pickup_points(state: dict) -> None:
    pp_ws5, meta_ws5 = state["pp"], state["meta"]

    st.subheader("Pickup Points vs. Source Stores, Real Coverage & Order Quality")
    st.caption("Workstream 5 — Reconciling `customer_orders` (1,000 customers) with `pickup_point_orders` (100% app sales).")
    st.info(
        "Key structural finding (aligned with WS1): `pickup_point` (customer pickup hub) ≠ `shop_branch` "
        "(supplying supermarket, 0% overlap; each pickup point receives stock from 45–215 source stores). "
        "`pickup_point_orders` captures 100% of app sales, while `customer_orders` is a 1,000-user sample."
    )

    rev_global_tot = float(pp_ws5["global_revenue_period"].sum())
    rev_sample_tot = float(pp_ws5["sample_revenue"].sum())
    k = st.columns(4)
    k[0].metric("Pickup points", f"{len(pp_ws5):,}")
    k[1].metric("Real app revenue (common period)", f"{rev_global_tot:,.0f} €")
    k[2].metric("Sample revenue (1,000 customers)", f"{rev_sample_tot:,.0f} €")
    k[3].metric("Sample revenue coverage", f"{rev_sample_tot / max(rev_global_tot, 1):.2%}")

    col_pp, col_mix = st.columns(2)
    pp_order = pp_ws5.sort_values("global_revenue_period", ascending=False)["pickup_point"].tolist()
    with col_pp:
        st.markdown("**Real app revenue (`pickup_point_orders`) vs. sample per hub**")
        pp_long = pp_ws5.melt(
            id_vars=["pickup_point", "sample_revenue_coverage", "n_source_branches", "sample_customers"],
            value_vars=["global_revenue_period", "sample_revenue"],
            var_name="Source",
            value_name="Revenue",
        )
        pp_long["Source"] = pp_long["Source"].map({
            "global_revenue_period": "Real app revenue",
            "sample_revenue": "Sample revenue (1,000 users)",
        })
        bar_pp = alt.Chart(pp_long).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("pickup_point:N", sort=pp_order, title=None, axis=alt.Axis(labelLimit=200)),
            yOffset=alt.YOffset("Source:N"),
            x=alt.X("Revenue:Q", title="Revenue (€)"),
            color=alt.Color(
                "Source:N",
                scale=alt.Scale(
                    domain=["Real app revenue", "Sample revenue (1,000 users)"],
                    range=["#257de0", "#00b894"],
                ),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=[
                alt.Tooltip("pickup_point:N", title="Pickup point"),
                alt.Tooltip("Source:N"),
                alt.Tooltip("Revenue:Q", title="Revenue (€)", format=",.0f"),
                alt.Tooltip("sample_revenue_coverage:Q", title="Sample coverage", format=".2%"),
                alt.Tooltip("n_source_branches:Q", title="Source stores"),
                alt.Tooltip("sample_customers:Q", title="Sample customers"),
            ],
        ).properties(height=alt.Step(24))
        st.altair_chart(bar_pp, width="stretch")

    with col_mix:
        st.markdown("**Customer segment mix per pickup point**")
        seg_cols = [c for c in pp_ws5.columns if c.startswith("customers_")]
        if seg_cols:
            mix_long = pp_ws5.melt(
                id_vars="pickup_point",
                value_vars=seg_cols,
                var_name="Segment",
                value_name="Customers",
            )
            mix_long["Segment"] = mix_long["Segment"].str.removeprefix("customers_")
            seg_domain = [s for s in SEGMENT_COLORS if s in mix_long["Segment"].unique()]
            seg_scale = alt.Scale(domain=seg_domain, range=[SEGMENT_COLORS[s] for s in seg_domain])
            bar_mix = alt.Chart(mix_long).mark_bar(stroke="white", strokeWidth=1).encode(
                y=alt.Y("pickup_point:N", sort=pp_order, title=None, axis=alt.Axis(labelLimit=200)),
                x=alt.X("Customers:Q", stack="normalize", title="Share of sample customers", axis=alt.Axis(format="%")),
                color=alt.Color("Segment:N", scale=seg_scale, legend=alt.Legend(orient="bottom", title=None)),
                tooltip=[
                    alt.Tooltip("pickup_point:N", title="Pickup point"),
                    alt.Tooltip("Segment:N"),
                    alt.Tooltip("Customers:Q", title="Customers", format=","),
                ],
            ).properties(height=alt.Step(24))
            st.altair_chart(bar_mix, width="stretch")

    flags = meta_ws5.get("quality_flags", {})
    n_order_lines = max(int(meta_ws5.get("n_order_lines", 0)), 1)
    if flags:
        st.markdown("**Data quality flags in `customer_orders`**")
        fq = pd.DataFrame([
            {"Flag": name, "Rows": int(val), "Share": int(val) / n_order_lines}
            for name, val in flags.items()
        ])
        st.dataframe(
            fq,
            hide_index=True,
            width="stretch",
            column_config={"Share": st.column_config.ProgressColumn("Share", format="percent", min_value=0, max_value=0.05)},
        )

    st.markdown("**Summary table by pickup point**")
    st.dataframe(
        pp_ws5,
        hide_index=True,
        width="stretch",
        column_config={
            "sample_revenue_coverage": st.column_config.ProgressColumn(
                "Revenue coverage",
                format="percent",
                min_value=0,
                max_value=float(max(0.01, pp_ws5["sample_revenue_coverage"].max())),
            ),
            "bio_share": st.column_config.ProgressColumn("Bio share", format="percent", min_value=0, max_value=1),
        },
    )
    st.download_button(
        "Download pickup points (CSV)",
        pp_ws5.to_csv(index=False).encode("utf-8"),
        "ws5_pickup_points.csv",
        "text/csv",
        key="ws5_dl_pp",
    )


def render_ws5_tabs(tabs: list, state: dict | None) -> None:
    """Render both WS5 tabs with a shared missing-export guard."""
    renderers = [
        _render_customers_churn,
        _render_pickup_points,
    ]
    for tab, renderer in zip(tabs, renderers):
        with tab:
            if state is None:
                st.info(WS5_ABSENT_MSG)
            else:
                renderer(state)
