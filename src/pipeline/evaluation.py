"""Model evaluation metrics and reporting for revenue prediction."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error — interpretable in rupee terms."""
    return mean_absolute_error(y_true, y_pred)


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error — penalizes large errors."""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error.

    Filters out zero/near-zero actuals to avoid division-by-zero.
    """
    mask = np.abs(y_true) > 1e-8
    if not mask.any():
        return float("inf")
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² score — proportion of variance explained."""
    return r2_score(y_true, y_pred)


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute all evaluation metrics for a single model."""
    return {
        "MAE": compute_mae(y_true, y_pred),
        "RMSE": compute_rmse(y_true, y_pred),
        "MAPE": compute_mape(y_true, y_pred),
        "R2": compute_r2(y_true, y_pred),
    }


def evaluate_all_models(results: dict) -> pd.DataFrame:
    """Evaluate all trained models and return a comparison table.

    Args:
        results: Dict from train_all_models(), mapping model name to
                 {'predictions': ..., 'y_test': ..., ...}

    Returns:
        DataFrame with one row per model and columns for each metric.
    """
    rows = []
    for model_name, result in results.items():
        metrics = evaluate_model(result["y_test"], result["predictions"])
        metrics["model"] = model_name

        # Add mean CV MAE if available
        if "cv_scores" in result:
            metrics["CV_MAE_mean"] = np.mean(result["cv_scores"])
            metrics["CV_MAE_std"] = np.std(result["cv_scores"])

        rows.append(metrics)

    df = pd.DataFrame(rows)
    # Reorder columns
    cols = ["model", "MAE", "RMSE", "MAPE", "R2"]
    if "CV_MAE_mean" in df.columns:
        cols += ["CV_MAE_mean", "CV_MAE_std"]
    return df[cols].sort_values("MAE")


def get_feature_importance(model, feature_cols: list[str]) -> pd.DataFrame:
    """Extract feature importances from a fitted tree-based model.

    Works with RandomForest and XGBoost.
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        raise ValueError(f"Model {type(model).__name__} has no feature_importances_")

    df = pd.DataFrame(
        {"feature": feature_cols, "importance": importances}
    ).sort_values("importance", ascending=False)
    return df.reset_index(drop=True)


def generate_report(results: dict) -> str:
    """Generate a text summary report of model evaluation."""
    eval_df = evaluate_all_models(results)

    lines = [
        "=" * 60,
        "MODEL EVALUATION REPORT",
        "=" * 60,
        "",
        "Metric Comparison:",
        eval_df.to_string(index=False),
        "",
    ]

    # Find best model by MAE
    best = eval_df.iloc[0]
    lines.append(f"Best model (by MAE): {best['model']} — MAE = {best['MAE']:.2f}")

    # Comparison: best model vs others
    if len(eval_df) > 1:
        worst = eval_df.iloc[-1]
        spread = worst["MAE"] - best["MAE"]
        lines.append(
            f"MAE spread across models: {spread:.2f} "
            f"(best: {best['model']}, worst: {worst['model']})"
        )

    # Feature importance for tree models
    for name in ["xgboost", "random_forest"]:
        if name in results and results[name].get("model") is not None:
            model = results[name]["model"]
            feat_cols = results[name]["feature_cols"]
            importance = get_feature_importance(model, feat_cols)
            lines.append(f"\nTop 10 features ({name}):")
            lines.append(importance.head(10).to_string(index=False))

    lines.append("\n" + "=" * 60)
    return "\n".join(lines)
