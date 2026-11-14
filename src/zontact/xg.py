"""Logistic-regression xG model and its evaluation against StatsBomb's own xG."""
from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from .features import FEATURES

SEED = 42
TEST_SIZE = 0.25
N_FOLDS = 5


def make_model() -> LogisticRegression:
    return LogisticRegression()


def fit(df: pd.DataFrame) -> LogisticRegression:
    return make_model().fit(df[FEATURES], df["goal"])


def _scores(y, p) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "log_loss": round(float(log_loss(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
    }


def evaluate(df: pd.DataFrame) -> dict:
    """Held-out test set and k-fold CV, each compared with StatsBomb xG on the same shots."""
    X, y, sb_xg = df[FEATURES], df["goal"], df["statsbomb_xg"]

    # 1) Stratified 75/25 train/test split
    X_tr, X_te, y_tr, y_te, _, sb_te = train_test_split(
        X, y, sb_xg, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    p_te = make_model().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]

    # 2) Stratified k-fold CV, out-of-fold predictions for every shot
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    p_oof = cross_val_predict(make_model(), X, y, cv=cv, method="predict_proba")[:, 1]

    return {
        "data": {"shots": int(len(df)), "goals": int(y.sum()), "goal_rate": round(float(y.mean()), 4)},
        "holdout": {
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "test_goals": int(y_te.sum()),
            "model": _scores(y_te, p_te),
            "statsbomb_xg": _scores(y_te, sb_te),
        },
        "cv": {
            "folds": N_FOLDS,
            "model": _scores(y, p_oof),
            "statsbomb_xg": _scores(y, sb_xg),
        },
    }
