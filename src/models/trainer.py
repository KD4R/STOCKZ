# src/models/trainer.py — ML model training, evaluation, and selection

import numpy as np
import pandas as pd
import logging
import json
import os
import sys
import joblib
from datetime import datetime

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, classification_report)
from xgboost import XGBClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config

logger = logging.getLogger(__name__)


# ─── Model Definitions ───────────────────────────────────────────────────────

def get_models() -> dict:
    return {
        "RandomForest": Pipeline([
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=20,
                n_jobs=-1,
                random_state=config.RANDOM_STATE
            ))
        ]),
        "GradientBoosting": Pipeline([
            ('scaler', StandardScaler()),
            ('clf', GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                min_samples_leaf=20,
                random_state=config.RANDOM_STATE
            ))
        ]),
        "XGBoost": Pipeline([
            ('scaler', StandardScaler()),
            ('clf', XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                min_child_weight=20,
                use_label_encoder=False,
                eval_metric='logloss',
                random_state=config.RANDOM_STATE,
                verbosity=0
            ))
        ])
    }


# ─── Train / Evaluate ────────────────────────────────────────────────────────

def train_test_split_time(df: pd.DataFrame, feature_cols: list):
    """Chronological train/test split."""
    n = len(df)
    split = int(n * (1 - config.TEST_SIZE))
    X = df[feature_cols].values
    y = df['target'].values

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    dates_test = df.index[split:]

    logger.info(f"Train: {split} rows | Test: {n - split} rows")
    return X_train, X_test, y_train, y_test, dates_test


def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_prob), 4),
    }


def train_all_models(df: pd.DataFrame, feature_cols: list) -> dict:
    logger.info("Starting model training...")
    X_train, X_test, y_train, y_test, dates_test = train_test_split_time(df, feature_cols)

    models = get_models()
    results = {}
    tscv = TimeSeriesSplit(n_splits=config.CV_FOLDS)

    for name, model in models.items():
        logger.info(f"Training {name}...")
        model.fit(X_train, y_train)

        # Cross-validation on training set
        cv_scores = cross_val_score(model, X_train, y_train, cv=tscv,
                                    scoring='roc_auc', n_jobs=-1)

        metrics = evaluate_model(model, X_test, y_test)
        metrics['cv_auc_mean'] = round(cv_scores.mean(), 4)
        metrics['cv_auc_std']  = round(cv_scores.std(), 4)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        results[name] = {
            "model":      model,
            "metrics":    metrics,
            "y_pred":     y_pred,
            "y_prob":     y_prob,
            "y_test":     y_test,
            "dates_test": dates_test,
        }
        logger.info(f"{name} | Acc={metrics['accuracy']} | AUC={metrics['roc_auc']} "
                    f"| CV-AUC={metrics['cv_auc_mean']}±{metrics['cv_auc_std']}")

    return results, X_train, X_test, y_train, y_test, dates_test


def select_best_model(results: dict) -> tuple:
    """Pick model with highest test ROC-AUC."""
    best_name = max(results, key=lambda k: results[k]['metrics']['roc_auc'])
    logger.info(f"Best model: {best_name} "
                f"(AUC={results[best_name]['metrics']['roc_auc']})")
    return best_name, results[best_name]


def get_feature_importance(model_pipeline, feature_cols: list) -> pd.DataFrame:
    """Extract feature importances from the classifier step."""
    clf = model_pipeline.named_steps['clf']
    if hasattr(clf, 'feature_importances_'):
        fi = pd.DataFrame({
            'feature':    feature_cols,
            'importance': clf.feature_importances_
        }).sort_values('importance', ascending=False)
        return fi
    return pd.DataFrame()


def save_model(model, path: str = None):
    path = path or config.MODEL_SAVE_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    logger.info(f"Model saved to {path}")


def load_model(path: str = None):
    path = path or config.MODEL_SAVE_PATH
    return joblib.load(path)


def save_metrics(all_metrics: dict, path: str = None):
    path = path or config.METRICS_SAVE_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Strip non-serialisable objects
    clean = {k: v['metrics'] for k, v in all_metrics.items()}
    with open(path, 'w') as f:
        json.dump(clean, f, indent=2)
    logger.info(f"Metrics saved to {path}")


if __name__ == "__main__":
    from src.data.collector import get_stock_data
    from src.features.engineer import engineer_features, get_feature_columns
    df = get_stock_data("AAPL")
    df = engineer_features(df)
    feat_cols = get_feature_columns(df)
    results, *_ = train_all_models(df, feat_cols)
    best_name, best = select_best_model(results)
    print(f"\nBest: {best_name}")
    print(best['metrics'])
