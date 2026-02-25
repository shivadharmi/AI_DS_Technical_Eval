"""Tests for model evaluation module."""

import numpy as np
import pandas as pd
import pytest
from src.pipeline.data_cleaning import load_and_clean
from src.pipeline.feature_engineering import create_prediction_dataset
from src.pipeline.model import train_all_models
from src.pipeline.evaluation import (
    compute_mae,
    compute_rmse,
    compute_mape,
    compute_r2,
    evaluate_model,
    evaluate_all_models,
    get_feature_importance,
    generate_report,
)


@pytest.fixture
def all_results(telemetry_path, revenue_path):
    tel, rev = load_and_clean(telemetry_path, revenue_path)
    df = create_prediction_dataset(tel, rev)
    return train_all_models(df)


class TestMetricCalculations:
    def test_mae_known_values(self):
        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([110.0, 190.0, 310.0])
        assert compute_mae(y_true, y_pred) == 10.0

    def test_rmse_known_values(self):
        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([100.0, 200.0, 300.0])
        assert compute_rmse(y_true, y_pred) == 0.0

    def test_rmse_penalizes_large_errors(self):
        y_true = np.array([100.0, 200.0])
        y_pred_spread = np.array([110.0, 210.0])
        y_pred_concentrated = np.array([100.0, 220.0])
        rmse_spread = compute_rmse(y_true, y_pred_spread)
        rmse_concentrated = compute_rmse(y_true, y_pred_concentrated)
        assert rmse_concentrated > rmse_spread

    def test_mape_known_values(self):
        y_true = np.array([100.0, 200.0])
        y_pred = np.array([110.0, 220.0])
        assert abs(compute_mape(y_true, y_pred) - 10.0) < 0.01

    def test_mape_handles_zeros(self):
        y_true = np.array([0.0, 200.0])
        y_pred = np.array([10.0, 220.0])
        result = compute_mape(y_true, y_pred)
        assert np.isfinite(result)

    def test_r2_perfect_predictions(self):
        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([100.0, 200.0, 300.0])
        assert compute_r2(y_true, y_pred) == 1.0

    def test_r2_range(self):
        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([150.0, 180.0, 280.0])
        r2 = compute_r2(y_true, y_pred)
        assert -1 <= r2 <= 1


class TestEvaluateModel:
    def test_returns_all_metrics(self):
        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([110.0, 190.0, 310.0])
        metrics = evaluate_model(y_true, y_pred)
        assert set(metrics.keys()) == {"MAE", "RMSE", "MAPE", "R2"}

    def test_all_metrics_finite(self):
        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([110.0, 190.0, 310.0])
        metrics = evaluate_model(y_true, y_pred)
        for k, v in metrics.items():
            assert np.isfinite(v), f"{k} is not finite"


class TestEvaluateAllModels:
    def test_returns_dataframe(self, all_results):
        df = evaluate_all_models(all_results)
        assert isinstance(df, pd.DataFrame)

    def test_one_row_per_model(self, all_results):
        df = evaluate_all_models(all_results)
        assert len(df) == len(all_results)

    def test_sorted_by_mae(self, all_results):
        df = evaluate_all_models(all_results)
        assert (df["MAE"].diff().dropna() >= 0).all()


class TestFeatureImportance:
    def test_returns_all_features(self, all_results):
        result = all_results["xgboost"]
        df = get_feature_importance(result["model"], result["feature_cols"])
        assert len(df) == len(result["feature_cols"])

    def test_sorted_descending(self, all_results):
        result = all_results["random_forest"]
        df = get_feature_importance(result["model"], result["feature_cols"])
        assert (df["importance"].diff().dropna() <= 0).all()

    def test_importances_sum_to_one(self, all_results):
        result = all_results["random_forest"]
        df = get_feature_importance(result["model"], result["feature_cols"])
        assert abs(df["importance"].sum() - 1.0) < 0.01


class TestGenerateReport:
    def test_report_is_string(self, all_results):
        report = generate_report(all_results)
        assert isinstance(report, str)

    def test_report_mentions_best_model(self, all_results):
        report = generate_report(all_results)
        assert "Best model" in report

    def test_report_has_model_comparison(self, all_results):
        report = generate_report(all_results)
        assert "MAE spread across models" in report

    def test_report_has_feature_importance(self, all_results):
        report = generate_report(all_results)
        assert "Top 10 features" in report
