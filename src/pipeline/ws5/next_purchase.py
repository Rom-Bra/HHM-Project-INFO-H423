"""Next-purchase recommendation via Random Forest repeat classification and multi-dimensional FP-Growth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from sklearn.ensemble import RandomForestClassifier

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
) -> tuple[pd.DataFrame, list[str]]:
    """Create boolean basket × item matrix (optionally enriched with customer segment tags) for FP-Growth."""
    top_items = orders_clean[level].value_counts().head(top_n).index.tolist()
    sub = orders_clean[orders_clean[level].isin(top_items)][["order_id", "user_id", level]].drop_duplicates(
        subset=["order_id", level]
    )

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
        if rules.empty:
            return freq, rules

    rules["cosine_is"] = rules["support"] / np.sqrt(
        rules["antecedent support"] * rules["consequent support"]
    )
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
        .agg(
            cnt_orders=("order_id", "nunique"),
            qty_sum=("quantity", "sum"),
            last_buy=("order_date", "max"),
        )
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
    item_pop = sub[level].value_counts(normalize=True).rename("item_pop")
    return agg.merge(item_pop, on=level, how="left")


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
    _, rules_fp = extract_fpgrowth_rules(
        df_bool, min_support=min_support_fp, min_confidence=0.15, min_lift=1.1, max_len=2
    )
    fp_lookup: dict[str, list[tuple[str, float]]] = {}
    if not rules_fp.empty:
        r1 = rules_fp[
            (rules_fp["antecedents"].apply(len) == 1) & (rules_fp["consequents"].apply(len) == 1)
        ]
        for _, row in r1.iterrows():
            ant = next(iter(row["antecedents"]))
            cons = next(iter(row["consequents"]))
            fp_lookup.setdefault(ant, []).append((cons, float(row["confidence"] * row["lift"])))
    return fp_lookup


def _fill_top_k(candidates: list[str], pop_top_k: list[str], k: int) -> list[str]:
    res = list(candidates[:k])
    for item in pop_top_k:
        if len(res) >= k:
            break
        if item not in res:
            res.append(item)
    return res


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
    rf_probs = {
        uid: dict(zip(grp[level], grp["prob_rf"])) for uid, grp in pairs_scored.groupby("user_id")
    }

    outputs: dict[str, dict[str, list[str]]] = {}
    for uid in users:
        fp_scores: dict[str, float] = {}
        for ant in recent_items.get(uid, []):
            for cons, score in fp_lookup.get(ant, []):
                fp_scores[cons] = fp_scores.get(cons, 0.0) + score

        rec_fp = _fill_top_k([item for item, _ in sorted(fp_scores.items(), key=lambda x: -x[1])], pop_top_k, k)
        rec_rf = _fill_top_k(rf_ranked.get(uid, []), pop_top_k, k)

        max_fp = max(fp_scores.values()) if fp_scores else 1.0
        u_probs = rf_probs.get(uid, {})
        candidates = set(u_probs.keys()) | set(fp_scores.keys()) | set(pop_top_k)
        hybrid_scores = {
            item: 0.75 * u_probs.get(item, 0.0) + 0.25 * (fp_scores.get(item, 0.0) / max(max_fp, 1e-9))
            for item in candidates
        }
        rec_hyb = [item for item, _ in sorted(hybrid_scores.items(), key=lambda x: -x[1])][:k]
        rec_cross = [
            item for item, _ in sorted(fp_scores.items(), key=lambda x: -x[1]) if item not in set(rec_rf)
        ][:3]

        outputs[uid] = {
            "pop": pop_top_k,
            "fp": rec_fp,
            "rf": rec_rf,
            "hybrid": rec_hyb,
            "cross_sell_fp": rec_cross,
        }
    return outputs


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
        max_date - pd.Timedelta(days=horizon_days)
        if cutoff_date is None
        else pd.Timestamp(cutoff_date).normalize()
    )

    hist = orders_clean[orders_clean["order_date"] <= cutoff_date].copy()
    future = orders_clean[
        (orders_clean["order_date"] > cutoff_date)
        & (orders_clean["order_date"] <= cutoff_date + pd.Timedelta(days=horizon_days))
    ].copy()

    top_items = hist[level].value_counts().head(top_n_items).index.tolist()
    hist_top = hist[hist[level].isin(top_items)].copy()
    future_top = future[future[level].isin(top_items)].copy()

    truth = future_top.groupby("user_id")[level].apply(set).to_dict()
    users_eval = sorted(set(hist_top["user_id"].unique()) & set(truth.keys()))
    pop_top_k = top_items[:k]

    fp_lookup = _build_fp_lookup(hist_top, level, top_n_items, min_support_fp)
    rf_next = _train_repeat_rf(hist_top, cutoff_date, horizon_days, level, users_eval)

    pairs_eval = _build_user_item_pairs(hist_top, cutoff_date, level, users_eval)
    pairs_eval["prob_rf"] = rf_next.predict_proba(pairs_eval[NEXT_ITEM_FEAT_COLS].values)[:, 1]

    outputs = _score_users_next_purchase(
        hist_top, pairs_eval, fp_lookup, pop_top_k, users_eval, level, k
    )

    model_keys = [
        ("Global Popularity", "pop"),
        ("FP-Growth Only", "fp"),
        ("RF Classifier (Repeat)", "rf"),
        ("Hybrid (RF + FP-Growth)", "hybrid"),
    ]
    metrics = {name: {"prec": [], "rec": [], "hit": []} for name, _ in model_keys}
    recs_rows = []

    for uid in users_eval:
        actual = truth[uid]
        u_rec = outputs[uid]
        for name, key in model_keys:
            recs = u_rec[key]
            hits = len(set(recs) & actual)
            metrics[name]["prec"].append(hits / k)
            metrics[name]["rec"].append(hits / len(actual))
            metrics[name]["hit"].append(1.0 if hits > 0 else 0.0)

        recs_rows.append(
            {
                "user_id": uid,
                "top_k_rf": u_rec["rf"],
                "top_k_hybrid": u_rec["hybrid"],
                "cross_sell_fp": u_rec["cross_sell_fp"],
                "n_actual_purchases": len(actual),
            }
        )

    df_eval = (
        pd.DataFrame(
            [
                {
                    "model": m,
                    f"precision@{k}": float(np.mean(vals["prec"])),
                    f"recall@{k}": float(np.mean(vals["rec"])),
                    f"hit_rate@{k}": float(np.mean(vals["hit"])),
                }
                for m, vals in metrics.items()
            ]
        )
        .sort_values(f"precision@{k}", ascending=False)
        .reset_index(drop=True)
    )
    return NextPurchaseEvalResult(metrics=df_eval, holdout_predictions=pd.DataFrame(recs_rows))


def predict_current_next_purchases(
    orders_clean: pd.DataFrame,
    horizon_days: int = 30,
    level: str = "product_concept_clean",
    top_n_items: int = 200,
    k: int = 5,
    min_support_fp: float = 0.008,
) -> pd.DataFrame:
    """Generate final top-K next-purchase recommendations for all customers at the latest date."""
    max_date = orders_clean["order_date"].max()
    top_items = orders_clean[level].value_counts().head(top_n_items).index.tolist()
    df_top = orders_clean[orders_clean[level].isin(top_items)].copy()
    pop_top_k = top_items[:k]
    users_all = sorted(orders_clean["user_id"].unique())

    rf_next = _train_repeat_rf(df_top, max_date, horizon_days, level, users_all)
    pairs_curr = _build_user_item_pairs(df_top, max_date, level, users_all)
    pairs_curr["prob_rf"] = rf_next.predict_proba(pairs_curr[NEXT_ITEM_FEAT_COLS].values)[:, 1]

    fp_lookup = _build_fp_lookup(df_top, level, top_n_items, min_support_fp)
    outputs = _score_users_next_purchase(
        df_top, pairs_curr, fp_lookup, pop_top_k, users_all, level, k
    )

    return pd.DataFrame(
        [
            {
                "user_id": uid,
                "next_purchases_rf": ", ".join(outputs[uid]["rf"]),
                "next_purchases_hybrid": ", ".join(outputs[uid]["hybrid"]),
                "cross_sell_fp": ", ".join(outputs[uid]["cross_sell_fp"]),
            }
            for uid in users_all
        ]
    )
