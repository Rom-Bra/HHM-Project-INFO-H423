"""Churn prediction using a customer-specific moving inactivity threshold and historical coherence checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, export_text

from .features import build_customer_features, compute_adaptive_churn_window

# `regular_client` is excluded here because it is a static full-horizon stratum label (would leak post-cutoff activity)
CHURN_FEATURE_COLS: list[str] = [
    "recency_days",
    "tenure_days",
    "n_orders",
    "n_items",
    "total_revenue_eur",
    "avg_basket_eur",
    "items_per_order",
    "avg_gap_days",
    "std_gap_days",
    "recency_gap_ratio",
    "orders_30d",
    "orders_prev_30d",
    "freq_ratio_30d",
    "avg_discount",
    "bio_share",
    "dlc_share",
    "category_entropy",
    "n_distinct_categories",
    "main_pp_share",
]


@dataclass
class ChurnDataset:
    X: pd.DataFrame
    y: pd.Series
    features_df: pd.DataFrame


@dataclass
class ChurnBenchmarkResult:
    scores: pd.DataFrame
    details: dict[str, dict]
    best_model: object
    tree_rules: str


def prepare_churn_dataset(
    orders_clean: pd.DataFrame,
    cutoff_date: pd.Timestamp | None = None,
    horizon_days: int = 60,
    mode: str = "adaptive",
    min_days: int = 21,
    max_days: int = 90,
    min_prior_orders: int = 1,
    recent_active_days: int | None = None,
) -> ChurnDataset:
    """Build a leak-free churn dataset using a personalized moving window or fixed horizon."""
    max_date = orders_clean["order_date"].max()
    req_horizon = max_days if mode == "adaptive" else horizon_days
    cutoff_date = (
        max_date - pd.Timedelta(days=req_horizon)
        if cutoff_date is None
        else pd.Timestamp(cutoff_date).normalize()
    )

    end_window = cutoff_date + pd.Timedelta(days=req_horizon)
    if end_window > max_date:
        raise ValueError(f"Target window ({end_window.date()}) exceeds max_date ({max_date.date()}).")

    feat_df = build_customer_features(orders_clean, ref_date=cutoff_date)
    feat_df = feat_df[feat_df["n_orders"] >= min_prior_orders].copy()
    if recent_active_days is not None:
        feat_df = feat_df[feat_df["recency_days"] <= recent_active_days].copy()

    if mode == "adaptive":
        feat_df["eval_window_days"] = compute_adaptive_churn_window(feat_df, min_days=min_days, max_days=max_days)
    elif mode == "fixed":
        feat_df["eval_window_days"] = int(horizon_days)
    else:
        raise ValueError(f"Unknown churn window mode: {mode}")

    future = orders_clean[
        (orders_clean["order_date"] > cutoff_date)
        & (orders_clean["order_date"] <= end_window)
    ]
    first_next = future.groupby("user_id")["order_date"].min().rename("next_order_date")
    feat_df = feat_df.merge(first_next, on="user_id", how="left")
    feat_df["days_to_next_order"] = (feat_df["next_order_date"] - cutoff_date).dt.days
    feat_df["churn"] = (
        feat_df["days_to_next_order"].isna() | (feat_df["days_to_next_order"] > feat_df["eval_window_days"])
    ).astype(int)

    return ChurnDataset(
        X=feat_df[CHURN_FEATURE_COLS].copy(),
        y=feat_df["churn"].copy(),
        features_df=feat_df,
    )


def train_and_evaluate_churn(
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: int = 5,
    random_state: int = 42,
) -> ChurnBenchmarkResult:
    """Benchmark Decision Tree (Entropy), Gaussian NB, Random Forest, and AdaBoost via Stratified k-fold CV."""
    models = {
        "Decision Tree (Entropy)": DecisionTreeClassifier(
            criterion="entropy", max_depth=4, min_samples_leaf=15, class_weight="balanced", random_state=random_state
        ),
        "Naïve Bayes (Gaussian)": GaussianNB(),
        # n_jobs=1 avoids IPython/Windows multiprocessing hang
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=random_state, n_jobs=1
        ),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=random_state),
    }

    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    score_rows = []
    details: dict[str, dict] = {}
    X_np, y_np = X.values, y.values

    for name, clf in models.items():
        y_pred_oof = np.zeros_like(y_np)
        y_prob_oof = np.zeros(len(y_np), dtype=float)
        accs, precs, recs, f1s = [], [], [], []

        for train_idx, test_idx in skf.split(X_np, y_np):
            clf.fit(X_np[train_idx], y_np[train_idx])
            pred = clf.predict(X_np[test_idx])
            prob = clf.predict_proba(X_np[test_idx])[:, 1]
            y_pred_oof[test_idx] = pred
            y_prob_oof[test_idx] = prob

            accs.append(accuracy_score(y_np[test_idx], pred))
            precs.append(precision_score(y_np[test_idx], pred, zero_division=0))
            recs.append(recall_score(y_np[test_idx], pred, zero_division=0))
            f1s.append(f1_score(y_np[test_idx], pred, zero_division=0))

        score_rows.append(
            {
                "model": name,
                "accuracy_mean": float(np.mean(accs)),
                "precision_mean": float(np.mean(precs)),
                "recall_mean": float(np.mean(recs)),
                "f1_mean": float(np.mean(f1s)),
                "f1_std": float(np.std(f1s)),
            }
        )
        details[name] = {
            "confusion_matrix": confusion_matrix(y_np, y_pred_oof),
            "y_pred_oof": y_pred_oof,
            "y_prob_oof": y_prob_oof,
        }

    scores_df = pd.DataFrame(score_rows).sort_values("f1_mean", ascending=False).reset_index(drop=True)
    best_model = models[scores_df.iloc[0]["model"]]
    best_model.fit(X_np, y_np)

    interp_tree = models["Decision Tree (Entropy)"]
    interp_tree.fit(X_np, y_np)
    tree_rules = export_text(interp_tree, feature_names=list(X.columns))

    return ChurnBenchmarkResult(scores=scores_df, details=details, best_model=best_model, tree_rules=tree_rules)


def score_churn_risk(
    model,
    orders_clean: pd.DataFrame,
    mode: str = "adaptive",
    horizon_days: int = 60,
    ref_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Score current churn probabilities and assign activity status using fixed or adaptive window."""
    customers = build_customer_features(orders_clean, ref_date=ref_date)
    customers["churn_prob"] = model.predict_proba(customers[CHURN_FEATURE_COLS].values)[:, 1]
    threshold = customers["churn_window_days"] if mode == "adaptive" else horizon_days
    inactive_label = "Inactive (>window)" if mode == "adaptive" else f"Inactive (>{horizon_days}d)"
    customers["activity_status"] = np.where(
        customers["recency_days"] > threshold,
        inactive_label,
        np.where(customers["churn_prob"] >= 0.5, "High-Risk Active", "Loyal Active"),
    )
    return customers


def backtest_churn_coherence(
    orders_clean: pd.DataFrame,
    cutoff_offsets: tuple[int, ...] = (180, 150, 120, 90),
    fixed_horizon: int = 60,
    min_days: int = 21,
    max_days: int = 90,
) -> pd.DataFrame:
    """Validate out-of-time churn prediction coherence across rolling historical cutoffs (Fixed 60d vs Adaptive)."""
    max_date = orders_clean["order_date"].max()
    offsets = sorted(cutoff_offsets, reverse=True)
    rows = []

    configs = [
        ("Fixed (60d)", "fixed"),
        (f"Adaptive (avg+3*std+7, {min_days}-{max_days}d)", "adaptive"),
    ]
    for label, mode in configs:
        train_cutoff = max_date - pd.Timedelta(days=offsets[0])
        tr_ds = prepare_churn_dataset(
            orders_clean, cutoff_date=train_cutoff, horizon_days=fixed_horizon, mode=mode, min_days=min_days, max_days=max_days
        )
        cv_res = train_and_evaluate_churn(tr_ds.X, tr_ds.y)
        best_name = cv_res.scores.iloc[0]["model"]

        for idx, offset in enumerate(offsets):
            cutoff = max_date - pd.Timedelta(days=offset)
            if idx == 0:
                df_eval = tr_ds.features_df
                y_true = tr_ds.y.values
                y_pred = cv_res.details[best_name]["y_pred_oof"]
                y_prob = cv_res.details[best_name]["y_prob_oof"]
                split_type = f"CV OOF (-{offset}d train)"
            else:
                ev_ds = prepare_churn_dataset(
                    orders_clean, cutoff_date=cutoff, horizon_days=fixed_horizon, mode=mode, min_days=min_days, max_days=max_days
                )
                df_eval = ev_ds.features_df
                y_true = ev_ds.y.values
                y_pred = cv_res.best_model.predict(ev_ds.X.values)
                y_prob = cv_res.best_model.predict_proba(ev_ds.X.values)[:, 1]
                split_type = "Out-of-time backtest"

            silent = df_eval[df_eval["recency_days"] > df_eval["eval_window_days"]]
            false_inactive = float(
                (silent["days_to_next_order"].notna() & (silent["days_to_next_order"] <= silent["eval_window_days"])).mean()
            ) if not silent.empty else 0.0
            realized = float(y_true.mean())
            predicted = float(y_prob.mean())

            rows.append(
                {
                    "cutoff_date": str(cutoff.date()),
                    "offset_days": int(offset),
                    "mode": label,
                    "split": split_type,
                    "best_model": best_name,
                    "median_window_days": int(df_eval["eval_window_days"].median()),
                    "n_customers": int(len(y_true)),
                    "realized_churn_rate": realized,
                    "predicted_churn_rate": predicted,
                    "calibration_gap": abs(predicted - realized),
                    "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                    "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                    "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                    "false_inactive_rate": false_inactive,
                }
            )
    return pd.DataFrame(rows)
