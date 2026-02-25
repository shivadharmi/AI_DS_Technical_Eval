"""Model building for next-day vehicle revenue prediction."""

import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from .feature_engineering import get_feature_columns, get_recommended_features


def time_based_split(
    df: pd.DataFrame, train_end_date: str, test_start_date: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset by date, respecting temporal ordering.

    Args:
        df: Dataset with a 'date' column.
        train_end_date: Last date to include in training (inclusive).
        test_start_date: First date to include in testing (inclusive).

    Returns:
        (train_df, test_df) tuple.
    """
    train = df[df["date"] <= pd.Timestamp(train_end_date)].copy()
    test = df[df["date"] >= pd.Timestamp(test_start_date)].copy()
    return train, test


def get_default_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Default split: days 1-11 for training, days 12-14 for testing.

    Since we lose day 1 (no lag features) and day 14 (no target), the usable
    date range is Jan 2 - Jan 13. We train on Jan 2-11, test on Jan 12-13.
    """
    return time_based_split(df, "2026-01-11", "2026-01-12")


def prepare_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    scale: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler | None]:
    """Extract feature/target arrays from train/test DataFrames.

    Args:
        train_df: Training DataFrame.
        test_df: Testing DataFrame.
        feature_cols: List of feature column names.
        scale: Whether to apply StandardScaler (needed for linear models).

    Returns:
        (X_train, X_test, y_train, y_test, scaler) tuple.
    """
    X_train = train_df[feature_cols].values
    X_test = test_df[feature_cols].values
    y_train = train_df["next_day_revenue"].values
    y_test = test_df["next_day_revenue"].values

    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler


def build_ridge(alpha: float = 10.0) -> Ridge:
    return Ridge(alpha=alpha)


def build_random_forest(random_state: int = 42) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=4,
        min_samples_leaf=10,
        max_features=0.5,
        random_state=random_state,
        n_jobs=-1,
    )


def build_xgboost(random_state: int = 42) -> XGBRegressor:
    return XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.7,
        colsample_bytree=0.5,
        reg_alpha=5.0,
        reg_lambda=10.0,
        min_child_weight=10,
        random_state=random_state,
    )


def cross_validate_model(
    model,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 3,
) -> list[float]:
    """Cross-validate using TimeSeriesSplit (respects temporal order).

    Returns list of MAE scores for each fold.
    """
    from sklearn.metrics import mean_absolute_error

    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []

    for train_idx, val_idx in tscv.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model_clone = _clone_model(model)
        model_clone.fit(X_tr, y_tr)
        preds = model_clone.predict(X_val)
        scores.append(mean_absolute_error(y_val, preds))

    return scores


def _clone_model(model):
    """Create a fresh copy of a model with the same hyperparameters."""
    from sklearn.base import clone

    return clone(model)


def train_all_models(
    df: pd.DataFrame,
) -> dict:
    """Train all models and return results.

    Trains three models — Ridge, Random Forest, and XGBoost — representing
    fundamentally different ML paradigms (penalized linear regression, bagging,
    boosting). Uses the optimal minimal feature set (5 high-importance features)
    selected through extensive experimentation to avoid overfitting on noise
    given ~450 training samples with near-zero telemetry-revenue correlation.

    Returns a dict mapping model names to:
        - 'model': trained model instance
        - 'predictions': test set predictions
        - 'y_test': actual test values
        - 'cv_scores': TimeSeriesSplit CV MAE scores
        - 'feature_cols': feature column names used
    """
    all_feature_cols = get_feature_columns(df)
    recommended_cols = get_recommended_features()
    train_df, test_df = get_default_split(df)

    # Drop rows where lag features are NaN (revenue_volatility needs 2+ prior days)
    train_df = train_df.dropna(subset=all_feature_cols).reset_index(drop=True)
    test_df = test_df.dropna(subset=all_feature_cols).reset_index(drop=True)

    results = {}

    # --- Recommended feature set (5 features) for all models ---
    X_train, X_test, y_train, y_test, _ = prepare_features(
        train_df, test_df, recommended_cols, scale=False
    )

    # --- Ridge Regression (scaled) ---
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    ridge = build_ridge(alpha=10.0)
    ridge.fit(X_train_s, y_train)
    results["ridge"] = {
        "model": ridge,
        "predictions": ridge.predict(X_test_s),
        "y_test": y_test,
        "cv_scores": cross_validate_model(ridge, X_train_s, y_train),
        "feature_cols": recommended_cols,
        "scaler": scaler,
    }

    # --- Random Forest (heavily regularized) ---
    rf = build_random_forest()
    rf.fit(X_train, y_train)
    results["random_forest"] = {
        "model": rf,
        "predictions": rf.predict(X_test),
        "y_test": y_test,
        "cv_scores": cross_validate_model(rf, X_train, y_train),
        "feature_cols": recommended_cols,
    }

    # --- XGBoost (heavily regularized) ---
    xgb = build_xgboost()
    xgb.fit(X_train, y_train)
    results["xgboost"] = {
        "model": xgb,
        "predictions": xgb.predict(X_test),
        "y_test": y_test,
        "cv_scores": cross_validate_model(xgb, X_train, y_train),
        "feature_cols": recommended_cols,
    }

    return results
