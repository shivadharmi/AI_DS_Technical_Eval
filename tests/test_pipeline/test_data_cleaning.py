"""Tests for data cleaning module."""

import pandas as pd
import numpy as np
import pytest
from src.pipeline.data_cleaning import (
    load_telemetry,
    load_revenue,
    validate_ranges,
    remove_duplicates,
    handle_missing_values,
    clean_telemetry,
    clean_revenue,
    load_and_clean,
)


class TestLoadData:
    def test_load_telemetry_parses_dates(self, telemetry_path):
        df = load_telemetry(telemetry_path)
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])

    def test_load_telemetry_columns(self, telemetry_path):
        df = load_telemetry(telemetry_path)
        expected_cols = {"vehicle_id", "timestamp", "speed", "soc", "temperature", "lat", "lng"}
        assert expected_cols == set(df.columns)

    def test_load_revenue_parses_dates(self, revenue_path):
        df = load_revenue(revenue_path)
        assert pd.api.types.is_datetime64_any_dtype(df["date"])

    def test_load_telemetry_row_count(self, telemetry_path):
        df = load_telemetry(telemetry_path)
        # 50 vehicles × 14 days × 24 hours = 16800
        assert len(df) == 16800

    def test_load_revenue_row_count(self, revenue_path):
        df = load_revenue(revenue_path)
        # 50 vehicles × 14 days = 700
        assert len(df) == 700


class TestValidateRanges:
    def test_valid_data_all_pass(self, sample_telemetry):
        result = validate_ranges(sample_telemetry)
        assert result["is_valid"].all()

    def test_negative_speed_flagged(self, sample_telemetry):
        df = sample_telemetry.copy()
        df.loc[0, "speed"] = -10
        result = validate_ranges(df)
        assert not result.loc[0, "is_valid"]

    def test_soc_over_100_flagged(self, sample_telemetry):
        df = sample_telemetry.copy()
        df.loc[0, "soc"] = 105
        result = validate_ranges(df)
        assert not result.loc[0, "is_valid"]

    def test_out_of_bounds_gps_flagged(self, sample_telemetry):
        df = sample_telemetry.copy()
        df.loc[0, "lat"] = 0.0  # not in Mumbai
        result = validate_ranges(df)
        assert not result.loc[0, "is_valid"]


class TestRemoveDuplicates:
    def test_removes_exact_duplicates(self, sample_telemetry):
        df = pd.concat([sample_telemetry, sample_telemetry.iloc[:2]], ignore_index=True)
        result = remove_duplicates(df, subset=["vehicle_id", "timestamp"])
        assert len(result) == len(sample_telemetry)


class TestHandleMissingValues:
    def test_fills_missing_with_median(self):
        df = pd.DataFrame(
            {
                "vehicle_id": ["VH_001"] * 5,
                "speed": [10.0, 20.0, np.nan, 40.0, 50.0],
            }
        )
        result = handle_missing_values(df, ["speed"])
        # Median of [10, 20, 40, 50] = 30
        assert result.loc[2, "speed"] == 30.0

    def test_no_nulls_after_cleaning(self, sample_telemetry):
        df = sample_telemetry.copy()
        df.loc[0, "speed"] = np.nan
        result = handle_missing_values(df, ["speed"])
        assert result["speed"].notna().all()


class TestCleanTelemetry:
    def test_no_nulls_in_critical_columns(self, telemetry_path):
        df = load_telemetry(telemetry_path)
        result = clean_telemetry(df)
        for col in ["speed", "soc", "temperature", "lat", "lng"]:
            assert result[col].notna().all(), f"Null found in {col}"

    def test_value_ranges_valid(self, telemetry_path):
        df = load_telemetry(telemetry_path)
        result = clean_telemetry(df)
        assert (result["speed"] >= 0).all()
        assert result["soc"].between(0, 100).all()
        assert result["lat"].between(18.8, 19.35).all()
        assert result["lng"].between(72.6, 73.1).all()

    def test_has_date_column(self, telemetry_path):
        df = load_telemetry(telemetry_path)
        result = clean_telemetry(df)
        assert "date" in result.columns

    def test_has_hour_column(self, telemetry_path):
        df = load_telemetry(telemetry_path)
        result = clean_telemetry(df)
        assert "hour" in result.columns
        assert result["hour"].between(0, 23).all()


class TestCleanRevenue:
    def test_no_negative_revenue(self, revenue_path):
        df = load_revenue(revenue_path)
        result = clean_revenue(df)
        assert (result["daily_revenue"] >= 0).all()

    def test_no_duplicate_vehicle_date(self, revenue_path):
        df = load_revenue(revenue_path)
        result = clean_revenue(df)
        assert not result.duplicated(subset=["vehicle_id", "date"]).any()

    def test_no_null_revenue(self, revenue_path):
        df = load_revenue(revenue_path)
        result = clean_revenue(df)
        assert result["daily_revenue"].notna().all()


class TestLoadAndClean:
    def test_returns_tuple_of_dataframes(self, telemetry_path, revenue_path):
        tel, rev = load_and_clean(telemetry_path, revenue_path)
        assert isinstance(tel, pd.DataFrame)
        assert isinstance(rev, pd.DataFrame)
