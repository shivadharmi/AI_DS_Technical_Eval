"""Tests for model building module."""

import pandas as pd
import numpy as np
import pytest
from src.pipeline.data_cleaning import load_and_clean
from src.pipeline.feature_engineering import create_prediction_dataset, get_feature_columns
from src.pipeline.model import (
    time_based_split,
    get_default_split,
    prepare_features,
    build_ridge,
    build_random_forest,
    build_xgboost,
    cross_validate_model,
    train_all_models,
)


@pytest.fixture
def prediction_df(telemetry_path, revenue_path):
    tel, rev = load_and_clean(telemetry_path, revenue_path)
    return create_prediction_dataset(tel, rev)


@pytest.fixture
def train_test(prediction_df):
    return get_default_split(prediction_df)


@pytest.fixture
def all_results(prediction_df):
    return train_all_models(prediction_df)


class TestTimeBasedSplit:
    def test_train_dates_before_cutoff(self, train_test):
        train, test = train_test
        assert train["date"].max() <= pd.Timestamp("2026-01-11")

    def test_test_dates_after_cutoff(self, train_test):
        train, test = train_test
        assert test["date"].min() >= pd.Timestamp("2026-01-12")

    def test_no_overlap(self, train_test):
        train, test = train_test
        train_dates = set(train["date"].unique())
        test_dates = set(test["date"].unique())
        assert train_dates.isdisjoint(test_dates)

    def test_temporal_ordering(self, train_test):
        train, test = train_test
        assert train["date"].max() < test["date"].min()


class TestPrepareFeatures:
    def test_shapes_match(self, prediction_df):
        train, test = get_default_split(prediction_df)
        feature_cols = get_feature_columns(prediction_df)
        train = train.dropna(subset=feature_cols)
        test = test.dropna(subset=feature_cols)
        X_train, X_test, y_train, y_test, _ = prepare_features(
            train, test, feature_cols
        )
        assert X_train.shape[0] == len(train)
        assert X_test.shape[0] == len(test)
        assert X_train.shape[1] == len(feature_cols)
        assert len(y_train) == len(train)
        assert len(y_test) == len(test)

    def test_scaling(self, prediction_df):
        train, test = get_default_split(prediction_df)
        feature_cols = get_feature_columns(prediction_df)
        train = train.dropna(subset=feature_cols)
        test = test.dropna(subset=feature_cols)
        X_train, X_test, _, _, scaler = prepare_features(
            train, test, feature_cols, scale=True
        )
        assert np.abs(X_train.mean(axis=0)).max() < 0.1
        assert scaler is not None


class TestModels:
    def test_ridge_produces_predictions(self, prediction_df):
        feature_cols = get_feature_columns(prediction_df)
        train, test = get_default_split(prediction_df)
        train = train.dropna(subset=feature_cols)
        test = test.dropna(subset=feature_cols)
        X_train, X_test, y_train, y_test, _ = prepare_features(
            train, test, feature_cols, scale=True
        )
        model = build_ridge()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert preds.shape == y_test.shape
        assert np.isfinite(preds).all()

    def test_random_forest_produces_predictions(self, prediction_df):
        feature_cols = get_feature_columns(prediction_df)
        train, test = get_default_split(prediction_df)
        train = train.dropna(subset=feature_cols)
        test = test.dropna(subset=feature_cols)
        X_train, X_test, y_train, y_test, _ = prepare_features(
            train, test, feature_cols
        )
        model = build_random_forest()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert preds.shape == y_test.shape
        assert (preds > 0).all()

    def test_xgboost_produces_predictions(self, prediction_df):
        feature_cols = get_feature_columns(prediction_df)
        train, test = get_default_split(prediction_df)
        train = train.dropna(subset=feature_cols)
        test = test.dropna(subset=feature_cols)
        X_train, X_test, y_train, y_test, _ = prepare_features(
            train, test, feature_cols
        )
        model = build_xgboost()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert preds.shape == y_test.shape
        assert np.isfinite(preds).all()


class TestCrossValidation:
    def test_returns_correct_number_of_scores(self, prediction_df):
        feature_cols = get_feature_columns(prediction_df)
        train, _ = get_default_split(prediction_df)
        train = train.dropna(subset=feature_cols)
        X_train, _, y_train, _, _ = prepare_features(
            train, train, feature_cols
        )
        model = build_random_forest()
        scores = cross_validate_model(model, X_train, y_train, n_splits=3)
        assert len(scores) == 3

    def test_scores_are_positive(self, prediction_df):
        feature_cols = get_feature_columns(prediction_df)
        train, _ = get_default_split(prediction_df)
        train = train.dropna(subset=feature_cols)
        X_train, _, y_train, _, _ = prepare_features(
            train, train, feature_cols
        )
        model = build_random_forest()
        scores = cross_validate_model(model, X_train, y_train)
        assert all(s > 0 for s in scores)


class TestTrainAllModels:
    def test_all_models_present(self, all_results):
        expected = {"ridge", "random_forest", "xgboost"}
        assert set(all_results.keys()) == expected

    def test_prediction_shapes(self, all_results):
        for name, result in all_results.items():
            assert result["predictions"].shape == result["y_test"].shape, (
                f"{name} prediction shape mismatch"
            )

