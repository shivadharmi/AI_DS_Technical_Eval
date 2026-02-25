"""Data cleaning and preprocessing for EV telemetry and revenue data."""

import pandas as pd
import numpy as np
from pathlib import Path

# Mumbai area bounding box (approximate)
MUMBAI_LAT_RANGE = (18.8, 19.35)
MUMBAI_LNG_RANGE = (72.6, 73.1)

# Valid ranges for telemetry fields
SPEED_RANGE = (0, 200)  # km/h
SOC_RANGE = (0, 100)  # percentage
TEMP_RANGE = (-10, 60)  # Celsius, generous range for sensor data


def load_telemetry(path: str | Path) -> pd.DataFrame:
    """Load telemetry CSV and parse timestamps."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df


def load_revenue(path: str | Path) -> pd.DataFrame:
    """Load daily revenue CSV and parse dates."""
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def validate_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Flag rows with out-of-range values. Adds an 'is_valid' column."""
    df = df.copy()

    valid_speed = df["speed"].between(*SPEED_RANGE)
    valid_soc = df["soc"].between(*SOC_RANGE)
    valid_temp = df["temperature"].between(*TEMP_RANGE)
    valid_lat = df["lat"].between(*MUMBAI_LAT_RANGE)
    valid_lng = df["lng"].between(*MUMBAI_LNG_RANGE)

    df["is_valid"] = valid_speed & valid_soc & valid_temp & valid_lat & valid_lng
    return df


def remove_duplicates(df: pd.DataFrame, subset: list[str]) -> pd.DataFrame:
    """Remove exact duplicate rows based on the given subset of columns."""
    return df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)


def handle_missing_values(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Impute missing numeric values with per-vehicle median; drop rows still null."""
    df = df.copy()
    for col in numeric_cols:
        df[col] = df.groupby("vehicle_id")[col].transform(
            lambda s: s.fillna(s.median())
        )
    # Drop any remaining rows where critical columns are still null
    df = df.dropna(subset=numeric_cols).reset_index(drop=True)
    return df


def detect_outliers_iqr(series: pd.Series, factor: float = 3.0) -> pd.Series:
    """Return boolean mask of outliers using IQR method.

    Uses a generous factor of 3.0 (instead of 1.5) to only flag extreme outliers.
    """
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    return ~series.between(lower, upper)


def clean_telemetry(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning pipeline for telemetry data.

    Steps:
    1. Remove duplicate (vehicle_id, timestamp) rows
    2. Impute missing numeric values with per-vehicle median
    3. Validate value ranges and flag invalid rows
    4. Remove invalid rows (out-of-range sensor values)
    5. Detect and flag extreme outliers (kept for transparency, not removed)
    """
    numeric_cols = ["speed", "soc", "temperature", "lat", "lng"]

    # 1. Remove duplicates
    df = remove_duplicates(df, subset=["vehicle_id", "timestamp"])

    # 2. Handle missing values
    df = handle_missing_values(df, numeric_cols)

    # 3. Validate ranges
    df = validate_ranges(df)

    # 4. Remove rows with out-of-range values
    invalid_count = (~df["is_valid"]).sum()
    if invalid_count > 0:
        df = df[df["is_valid"]].reset_index(drop=True)

    # 5. Flag extreme outliers (but keep them — they may be real)
    for col in ["speed", "soc", "temperature"]:
        df[f"{col}_outlier"] = detect_outliers_iqr(df[col])

    # Add derived date column for easy joins
    df["date"] = df["timestamp"].dt.date
    df["date"] = pd.to_datetime(df["date"])
    df["hour"] = df["timestamp"].dt.hour

    return df


def clean_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Clean revenue data: remove duplicates, handle nulls, validate positive revenue."""
    df = remove_duplicates(df, subset=["vehicle_id", "date"])

    # Drop rows with missing revenue
    df = df.dropna(subset=["daily_revenue"]).reset_index(drop=True)

    # Revenue must be non-negative
    df = df[df["daily_revenue"] >= 0].reset_index(drop=True)

    return df


def load_and_clean(
    telemetry_path: str | Path, revenue_path: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience function: load and clean both datasets."""
    telemetry = load_telemetry(telemetry_path)
    revenue = load_revenue(revenue_path)

    telemetry_clean = clean_telemetry(telemetry)
    revenue_clean = clean_revenue(revenue)

    return telemetry_clean, revenue_clean
