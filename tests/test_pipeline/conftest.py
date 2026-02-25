"""Shared test fixtures for pipeline tests."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data"
TELEMETRY_PATH = DATA_DIR / "telemetry_test_data.csv"
REVENUE_PATH = DATA_DIR / "daily_revenue_test_data.csv"


@pytest.fixture
def telemetry_path():
    return TELEMETRY_PATH


@pytest.fixture
def revenue_path():
    return REVENUE_PATH


@pytest.fixture
def raw_telemetry():
    return pd.read_csv(TELEMETRY_PATH, parse_dates=["timestamp"])


@pytest.fixture
def raw_revenue():
    return pd.read_csv(REVENUE_PATH, parse_dates=["date"])


@pytest.fixture
def sample_telemetry():
    """Small synthetic telemetry DataFrame for unit tests."""
    return pd.DataFrame(
        {
            "vehicle_id": ["VH_001"] * 5 + ["VH_002"] * 5,
            "timestamp": pd.date_range("2026-01-01", periods=5, freq="h").tolist()
            + pd.date_range("2026-01-01", periods=5, freq="h").tolist(),
            "speed": [30.0, 50.0, 0.0, 70.0, 40.0, 20.0, 60.0, 10.0, 80.0, 35.0],
            "soc": [80.0, 70.0, 60.0, 50.0, 40.0, 90.0, 85.0, 75.0, 65.0, 55.0],
            "temperature": [
                30.0, 32.0, 28.0, 36.0, 31.0, 29.0, 33.0, 27.0, 37.0, 30.0
            ],
            "lat": [19.0, 19.05, 19.1, 19.02, 19.08, 19.0, 19.05, 19.1, 19.02, 19.08],
            "lng": [
                72.8, 72.85, 72.9, 72.82, 72.88, 72.8, 72.85, 72.9, 72.82, 72.88
            ],
        }
    )


@pytest.fixture
def sample_revenue():
    """Small synthetic revenue DataFrame for unit tests."""
    return pd.DataFrame(
        {
            "vehicle_id": ["VH_001", "VH_001", "VH_002", "VH_002"],
            "date": pd.to_datetime(
                ["2026-01-01", "2026-01-02", "2026-01-01", "2026-01-02"]
            ),
            "daily_revenue": [10000.0, 12000.0, 9000.0, 11000.0],
        }
    )
