"""Next-purchase recommendation via Random Forest repeat classification and multi-dimensional FP-Growth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from sklearn.ensemble import RandomForestClassifier

from ..ws1 import unifier

NEXT_ITEM_FEAT_COLS: list[str] = [
    "cnt_orders",
    "qty_sum",
    "u_orders",
    "rel_freq",
    "item_recency",
    "cnt_recent",
    "item_pop",
]


@dataclass
class NextPurchaseEvalResult:
    metrics: pd.DataFrame
    holdout_predictions: pd.DataFrame


def build_transaction_baskets(
    orders_clean: pd.DataFrame,
    level: str = "product_concept_clean",
    top_n: int = 200,
    segment_map: pd.Series | None = None,
    normalize_items: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Create boolean basket × item matrix (optionally enriched with customer segment tags) for FP-Growth."""
    work = orders_clean[["order_id", "user_id", level]].copy()
    if normalize_items:
        if level == "product_concept_clean" and "product_concept_canon" in orders_clean.columns:
            work[level] = orders_clean["product_concept_canon"]
        else:
            work[level] = unifier(work[level])
        work = work.dropna(subset=[level])

    top_items = work[level].value_counts().head(top_n).index.tolist()
    sub = work[work[level].isin(top_items)].drop_duplicates(subset=["order_id", level])

    df_bool = pd.crosstab(sub["order_id"], sub[level]).astype(bool)
    if segment_map is not None:
        user_per_order = sub.drop_duplicates("order_id").set_index("order_id")["user_id"]
        segs = user_per_order.map(segment_map).reindex(df_bool.index)
        for seg_val in segs.dropna().unique():
            df_bool[f"SEG::{seg_val}"] = (segs == seg_val).values

    return df_bool, top_items


def extract_fpgrowth_rules(
    df_bool: pd.DataFrame,
    min_support: float = 0.01,
    min_confidence: float = 0.2,
    min_lift: float = 1.2,
    max_len: int = 3,
    exclude_segment_consequent: bool = True,
    require_segment_antecedent: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mine frequent itemsets via FP-Growth and compute Support, Confidence, Lift, Cosine (IS), and Jaccard."""
    freq = fpgrowth(df_bool, min_support=min_support, use_colnames=True, max_len=max_len)
    if freq.empty:
        return freq, pd.DataFrame()

    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    if rules.empty:
        return freq, rules

    if exclude_segment_consequent:
        mask_prod = ~rules["consequents"].apply(lambda fs: any(str(x).startswith("SEG::") for x in fs))
        rules = rules[mask_prod].copy()
    if require_segment_antecedent and not rules.empty:
        mask_seg = rules["antecedents"].apply(lambda fs: any(str(x).startswith("SEG::") for x in fs))
        rules = rules[mask_seg].copy()
    if rules.empty:
        return freq, rules

    rules["cosine_is"] = rules["support"] / np.sqrt(rules["antecedent support"] * rules["consequent support"])
    denom_jacc = rules["antecedent support"] + rules["consequent support"] - rules["support"]
    rules["jaccard"] = np.where(denom_jacc > 0, rules["support"] / denom_jacc, 0.0)
    rules = rules[rules["lift"] >= min_lift].sort_values(["lift", "confidence"], ascending=False)
    return freq, rules.reset_index(drop=True)


def _build_user_item_pairs(
    df_base: pd.DataFrame,
    ref_dt: pd.Timestamp,
    level: str,
    target_users: list[str] | None = None,
) -> pd.DataFrame:
    sub = df_base if target_users is None else df_base[df_base["user_id"].isin(target_users)]
    if sub.empty:
        return pd.DataFrame()
    u_orders = sub.groupby("user_id")["order_id"].nunique().rename("u_orders")
    agg = (
        sub.groupby(["user_id", level], as_index=False)
        .agg(cnt_orders=("order_id", "nunique"), qty_sum=("quantity", "sum"), last_buy=("order_date", "max"))
        .merge(u_orders, on="user_id")
    )
    agg["rel_freq"] = agg["cnt_orders"] / agg["u_orders"]
    agg["item_recency"] = (ref_dt - agg["last_buy"]).dt.days
    recent = (
        sub[sub["order_date"] > ref_dt - pd.Timedelta(days=30)]
        .groupby(["user_id", level])["order_id"]
        .nunique()
        .rename("cnt_recent")
    )
    agg = agg.merge(recent, on=["user_id", level], how="left")
    agg["cnt_recent"] = agg["cnt_recent"].fillna(0.0)
    return agg.merge(sub[level].value_counts(normalize=True).rename("item_pop"), on=level, how="left")


def _train_repeat_rf(
    df_items: pd.DataFrame,
    cutoff_date: pd.Timestamp,
    horizon_days: int,
    level: str,
    target_users: list[str],
) -> RandomForestClassifier:
    split_train = cutoff_date - pd.Timedelta(days=horizon_days)
    hist_tr = df_items[df_items["order_date"] <= split_train]
    target_tr = df_items[(df_items["order_date"] > split_train) & (df_items["order_date"] <= cutoff_date)]

    pairs_tr = _build_user_item_pairs(hist_tr, split_train, level, target_users)
    labels_tr = target_tr[["user_id", level]].drop_duplicates().assign(bought_next=1)
    pairs_tr = pairs_tr.merge(labels_tr, on=["user_id", level], how="left")
    pairs_tr["bought_next"] = pairs_tr["bought_next"].fillna(0).astype(int)

    rf = RandomForestClassifier(
        n_estimators=150, max_depth=8, min_samples_leaf=10, class_weight="balanced", random_state=42, n_jobs=1
    )
    rf.fit(pairs_tr[NEXT_ITEM_FEAT_COLS].values, pairs_tr["bought_next"].values)
    return rf


def _build_fp_lookup(
    hist_top: pd.DataFrame,
    level: str,
    top_n_items: int,
    min_support_fp: float,
) -> dict[str, list[tuple[str, float]]]:
    df_bool, _ = build_transaction_baskets(hist_top, level=level, top_n=top_n_items)
    _, rules_fp = extract_fpgrowth_rules(df_bool, min_support=min_support_fp, min_confidence=0.15, min_lift=1.1, max_len=2)
    fp_lookup: dict[str, list[tuple[str, float]]] = {}
    if not rules_fp.empty:
        r1 = rules_fp[(rules_fp["antecedents"].apply(len) == 1) & (rules_fp["consequents"].apply(len) == 1)]
        for _, row in r1.iterrows():
            fp_lookup.setdefault(next(iter(row["antecedents"])), []).append(
                (next(iter(row["consequents"])), float(row["confidence"] * row["lift"]))
            )
    return fp_lookup


def _fill_top_k(candidates: list[str], pop_top_k: list[str], k: int) -> list[str]:
    res = list(candidates[:k])
    for item in pop_top_k:
        if len(res) >= k:
            break
        if item not in res:
            res.append(item)
    return res


def _score_single_user(
    recent_ants: list[str],
    rf_items: list[str],
    u_probs: dict[str, float],
    fp_lookup: dict[str, list[tuple[str, float]]],
    pop_top_k: list[str],
    k: int,
) -> dict[str, list[str]]:
    fp_scores: dict[str, float] = {}
    for ant in recent_ants:
        for cons, score in fp_lookup.get(ant, []):
            fp_scores[cons] = fp_scores.get(cons, 0.0) + score

    fp_ranked = [item for item, _ in sorted(fp_scores.items(), key=lambda x: -x[1])]
    rec_fp = _fill_top_k(fp_ranked, pop_top_k, k)
    rec_rf = _fill_top_k(rf_items, pop_top_k, k)

    max_fp = max(fp_scores.values()) if fp_scores else 1.0
    candidates = set(u_probs) | set(fp_scores) | set(pop_top_k)
    hybrid_scores = {
        item: 0.75 * u_probs.get(item, 0.0) + 0.25 * (fp_scores.get(item, 0.0) / max(max_fp, 1e-9))
        for item in candidates
    }
    return {
        "pop": pop_top_k,
        "fp": rec_fp,
        "rf": rec_rf,
        "hybrid": [item for item, _ in sorted(hybrid_scores.items(), key=lambda x: -x[1])][:k],
        "cross_sell_fp": [item for item in fp_ranked if item not in set(rec_rf)][:3],
    }


def _score_users_next_purchase(
    hist_top: pd.DataFrame,
    pairs_scored: pd.DataFrame,
    fp_lookup: dict[str, list[tuple[str, float]]],
    pop_top_k: list[str],
    users: list[str],
    level: str,
    k: int,
) -> dict[str, dict[str, list[str]]]:
    recent_items = (
        hist_top.sort_values("order_date")
        .groupby("user_id")[level]
        .apply(lambda s: list(dict.fromkeys(s.tail(10))))
        .to_dict()
    )
    rf_ranked = {
        uid: grp.sort_values("prob_rf", ascending=False)[level].tolist()
        for uid, grp in pairs_scored.groupby("user_id")
    }
    rf_probs = {uid: dict(zip(grp[level], grp["prob_rf"])) for uid, grp in pairs_scored.groupby("user_id")}

    return {
        uid: _score_single_user(
            recent_items.get(uid, []), rf_ranked.get(uid, []), rf_probs.get(uid, {}), fp_lookup, pop_top_k, k
        )
        for uid in users
    }


def _compute_holdout_metrics(
    outputs: dict[str, dict[str, list[str]]],
    truth: dict[str, set[str]],
    users_eval: list[str],
    k: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_keys = [
        ("Global Popularity", "pop"),
        ("FP-Growth Only", "fp"),
        ("RF Classifier (Repeat)", "rf"),
        ("Hybrid (RF + FP-Growth)", "hybrid"),
    ]
    metrics = {name: {"prec": [], "rec": [], "hit": []} for name, _ in model_keys}
    recs_rows = []

    for uid in users_eval:
        actual, u_rec = truth[uid], outputs[uid]
        for name, key in model_keys:
            hits = len(set(u_rec[key]) & actual)
            metrics[name]["prec"].append(hits / k)
            metrics[name]["rec"].append(hits / len(actual))
            metrics[name]["hit"].append(1.0 if hits > 0 else 0.0)
        recs_rows.append({
            "user_id": uid,
            "top_k_rf": u_rec["rf"],
            "top_k_hybrid": u_rec["hybrid"],
            "cross_sell_fp": u_rec["cross_sell_fp"],
            "n_actual_purchases": len(actual),
        })

    df_eval = pd.DataFrame([
        {
            "model": m,
            f"precision@{k}": float(np.mean(v["prec"])),
            f"recall@{k}": float(np.mean(v["rec"])),
            f"hit_rate@{k}": float(np.mean(v["hit"])),
        }
        for m, v in metrics.items()
    ]).sort_values(f"precision@{k}", ascending=False).reset_index(drop=True)
    return df_eval, pd.DataFrame(recs_rows)


def evaluate_next_purchase(
    orders_clean: pd.DataFrame,
    cutoff_date: pd.Timestamp | None = None,
    horizon_days: int = 30,
    level: str = "product_concept_clean",
    top_n_items: int = 200,
    k: int = 5,
    min_support_fp: float = 0.008,
) -> NextPurchaseEvalResult:
    """Evaluate next-purchase recommendations on a temporal holdout using Precision@K, Recall@K, and HitRate@K."""
    max_date = orders_clean["order_date"].max()
    cutoff_date = (
        max_date - pd.Timedelta(days=horizon_days) if cutoff_date is None else pd.Timestamp(cutoff_date).normalize()
    )

    hist = orders_clean[orders_clean["order_date"] <= cutoff_date]
    future = orders_clean[
        (orders_clean["order_date"] > cutoff_date)
        & (orders_clean["order_date"] <= cutoff_date + pd.Timedelta(days=horizon_days))
    ]

    top_items = hist[level].value_counts().head(top_n_items).index.tolist()
    hist_top = hist[hist[level].isin(top_items)].copy()
    future_top = future[future[level].isin(top_items)].copy()

    truth = future_top.groupby("user_id")[level].apply(set).to_dict()
    users_eval = sorted(set(hist_top["user_id"].unique()) & set(truth))

    fp_lookup = _build_fp_lookup(hist_top, level, top_n_items, min_support_fp)
    rf_next = _train_repeat_rf(hist_top, cutoff_date, horizon_days, level, users_eval)
    pairs_eval = _build_user_item_pairs(hist_top, cutoff_date, level, users_eval)
    pairs_eval["prob_rf"] = rf_next.predict_proba(pairs_eval[NEXT_ITEM_FEAT_COLS].values)[:, 1]

    outputs = _score_users_next_purchase(hist_top, pairs_eval, fp_lookup, top_items[:k], users_eval, level, k)
    df_eval, recs_df = _compute_holdout_metrics(outputs, truth, users_eval, k)
    return NextPurchaseEvalResult(metrics=df_eval, holdout_predictions=recs_df)


def _build_ws6_fp_lookup(
    regles_ws6: pd.DataFrame,
    niveau: str = "concept",
    min_lift: float = 1.1,
) -> dict[str, list[tuple[str, float]]]:
    r = regles_ws6[(regles_ws6["niveau"] == niveau) & (regles_ws6["lift"] >= min_lift)].copy()
    r = r.sort_values(["confiance", "n_clients"], ascending=False)
    lookup: dict[str, list[tuple[str, float]]] = {}
    for row in r.itertuples(index=False):
        lookup.setdefault(str(row.A), []).append((str(row.B), float(row.confiance * row.lift)))
    return lookup


def compute_concept_availability(
    orders_clean: pd.DataFrame,
    dispo: pd.DataFrame,
    recent_days: int = 30,
) -> pd.DataFrame:
    """Summarize recent WS1 availability (`dispo.parquet`) per canonical product concept."""
    req_cols = {"ean_code", "snapshot_date", "diagnostic", "stock_debut"}
    if dispo.empty or not req_cols.issubset(dispo.columns):
        return pd.DataFrame(columns=["concept", "avail_obs", "in_stock_rate", "stock_insuffisant_share", "availability_status"])

    if "product_concept_canon" in orders_clean.columns:
        ean_map = orders_clean[["ean_code", "product_concept_canon"]].drop_duplicates().rename(
            columns={"product_concept_canon": "concept"}
        )
    else:
        ean_map = orders_clean[["ean_code", "product_concept_clean"]].drop_duplicates().copy()
        ean_map["concept"] = unifier(ean_map["product_concept_clean"])
    ean_map = ean_map.dropna(subset=["concept"])[["ean_code", "concept"]].drop_duplicates("ean_code")

    max_dt = pd.to_datetime(dispo["snapshot_date"]).max()
    recent = dispo[pd.to_datetime(dispo["snapshot_date"]) >= max_dt - pd.Timedelta(days=recent_days)].copy()
    recent["in_stock"] = (recent["diagnostic"] != "pas_de_stock") & (recent["stock_debut"] > 0)
    recent["is_insuff"] = recent["diagnostic"] == "stock_insuffisant"

    joined = recent.merge(ean_map, on="ean_code", how="inner")
    if joined.empty:
        return pd.DataFrame(columns=["concept", "avail_obs", "in_stock_rate", "stock_insuffisant_share", "availability_status"])

    agg = joined.groupby("concept", as_index=False).agg(
        avail_obs=("ean_code", "size"),
        in_stock_rate=("in_stock", "mean"),
        stock_insuffisant_share=("is_insuff", "mean"),
    )
    agg["availability_status"] = np.select(
        [(agg["in_stock_rate"] >= 0.70) & (agg["stock_insuffisant_share"] < 0.60), agg["in_stock_rate"] >= 0.30],
        ["OK", "Limited (stock_insuffisant)"],
        default="Low / Unavailable",
    )
    return agg


def _format_availability_note(items: list[str], avail_map: dict[str, tuple[str, float]]) -> tuple[str, bool]:
    parts, alert = [], False
    for item in items:
        status, rate = avail_map.get(item, ("Unknown", np.nan))
        if status in {"Limited (stock_insuffisant)", "Low / Unavailable"}:
            alert = True
        rate_str = f" ({rate:.0%})" if pd.notna(rate) else ""
        parts.append(f"{item}: {status}{rate_str}")
    return " | ".join(parts), alert


def predict_current_next_purchases(
    orders_clean: pd.DataFrame,
    horizon_days: int = 30,
    level: str = "product_concept_clean",
    top_n_items: int = 200,
    k: int = 5,
    min_support_fp: float = 0.008,
    regles_ws6: pd.DataFrame | None = None,
    dispo: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Generate final top-K next-purchase recommendations for all customers, aligned with WS6 rules & WS1 stock."""
    work = orders_clean.copy()
    use_ws6 = regles_ws6 is not None and not regles_ws6.empty
    if use_ws6:
        if level == "product_concept_clean" and "product_concept_canon" in work.columns:
            work[level] = work["product_concept_canon"]
        else:
            work[level] = unifier(work[level])
        work = work.dropna(subset=[level])

    max_date = work["order_date"].max()
    top_items = work[level].value_counts().head(top_n_items).index.tolist()
    df_top = work[work[level].isin(top_items)].copy()
    users_all = sorted(orders_clean["user_id"].unique())

    rf_next = _train_repeat_rf(df_top, max_date, horizon_days, level, users_all)
    pairs_curr = _build_user_item_pairs(df_top, max_date, level, users_all)
    pairs_curr["prob_rf"] = rf_next.predict_proba(pairs_curr[NEXT_ITEM_FEAT_COLS].values)[:, 1]

    fp_lookup = (
        _build_ws6_fp_lookup(regles_ws6)
        if use_ws6
        else _build_fp_lookup(df_top, level, top_n_items, min_support_fp)
    )
    outputs = _score_users_next_purchase(df_top, pairs_curr, fp_lookup, top_items[:k], users_all, level, k)

    avail_map: dict[str, tuple[str, float]] = {}
    if dispo is not None and not dispo.empty:
        avail_df = compute_concept_availability(orders_clean, dispo)
        avail_map = {
            str(r.concept): (str(r.availability_status), float(r.in_stock_rate))
            for r in avail_df.itertuples(index=False)
        }

    rows = []
    for uid in users_all:
        u_out = outputs[uid]
        row = {
            "user_id": uid,
            "next_purchases_rf": ", ".join(u_out["rf"]),
            "next_purchases_hybrid": ", ".join(u_out["hybrid"]),
            "cross_sell_fp": ", ".join(u_out["cross_sell_fp"]),
        }
        if avail_map:
            note, alert = _format_availability_note(u_out["hybrid"], avail_map)
            row["next_purchases_availability"] = note
            row["hybrid_stock_alert"] = alert
        rows.append(row)
    return pd.DataFrame(rows)
