"""Feature engineering: aggregate hourly telemetry into daily features per vehicle."""

import pandas as pd
import numpy as np


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Approximate distance in km between two GPS points using the Haversine formula."""
    R = 6371.0  # Earth radius in km
    lat1, lng1, lat2, lng2 = map(np.radians, [lat1, lng1, lat2, lng2])
    dlat = lat2 - lat1
    dlng = lng2 - lng1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlng / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def compute_daily_distance(group: pd.DataFrame) -> float:
    """Estimate total daily distance from sequential GPS points."""
    if len(group) < 2:
        return 0.0
    lats = group["lat"].values
    lngs = group["lng"].values
    distances = [
        _haversine_km(lats[i], lngs[i], lats[i + 1], lngs[i + 1])
        for i in range(len(lats) - 1)
    ]
    return sum(distances)


def compute_speed_features(group: pd.DataFrame) -> dict:
    """Compute speed-based features from hourly telemetry."""
    speed = group["speed"]
    return {
        "speed_mean": speed.mean(),
        "speed_std": speed.std(),
        "speed_max": speed.max(),
        "speed_min": speed.min(),
        "speed_median": speed.median(),
        "high_speed_hours": (speed > 60).sum(),  # hours above 60 km/h
    }


def compute_soc_features(group: pd.DataFrame) -> dict:
    """Compute battery state-of-charge features."""
    soc = group["soc"]
    return {
        "soc_mean": soc.mean(),
        "soc_std": soc.std(),
        "soc_min": soc.min(),
        "soc_range": soc.max() - soc.min(),
        "soc_end_of_day": soc.iloc[-1] if len(soc) > 0 else np.nan,
    }


def compute_temp_features(group: pd.DataFrame) -> dict:
    """Compute temperature features."""
    temp = group["temperature"]
    return {
        "temp_mean": temp.mean(),
        "temp_max": temp.max(),
        "temp_min": temp.min(),
        "high_temp_hours": (temp > 35).sum(),  # hours above 35°C
    }


def compute_trip_features(group: pd.DataFrame) -> dict:
    """Compute trip/movement features."""
    speed = group["speed"]
    # Count transitions from idle (<5) to moving (>=5) as trip starts
    moving = (speed >= 5).astype(int)
    trip_starts = (moving.diff() == 1).sum()
    active_hours = (speed >= 5).sum()
    total_distance = compute_daily_distance(group)

    return {
        "num_trips": trip_starts,
        "active_hours": active_hours,
        "total_distance_km": total_distance,
    }


def aggregate_daily_features(telemetry_clean: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly telemetry into daily features per vehicle.

    Args:
        telemetry_clean: Cleaned telemetry with 'date' and 'hour' columns.

    Returns:
        DataFrame with one row per (vehicle_id, date) and engineered features.
    """
    records = []

    for (vid, date), group in telemetry_clean.groupby(["vehicle_id", "date"]):
        group = group.sort_values("hour")
        features = {"vehicle_id": vid, "date": date}
        features.update(compute_speed_features(group))
        features.update(compute_soc_features(group))
        features.update(compute_temp_features(group))
        features.update(compute_trip_features(group))
        records.append(features)

    df = pd.DataFrame(records)
    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar-based temporal features."""
    df = df.copy()
    df["day_of_week"] = df["date"].dt.dayofweek  # 0=Mon, 6=Sun
    return df


def add_lag_features(df: pd.DataFrame, revenue: pd.DataFrame) -> pd.DataFrame:
    """Add lag features for next-day prediction.

    CRITICAL: We only use information from BEFORE the prediction day to avoid
    data leakage. Features from day D are used to predict revenue on day D+1.

    This function merges revenue and creates:
    - prev_day_revenue: revenue from day D (to predict D+1)
    - rolling_3d_avg_revenue: 3-day rolling mean of revenue ending on day D
    - expanding_mean_revenue: cumulative mean of all prior days' revenue
    - revenue_volatility: rolling std of revenue (captures consistency)
    - prev_day_speed_mean, prev_day_soc_mean: prior day's telemetry aggregates
    """
    df = df.copy()

    # Merge same-day revenue (this is the TARGET for day D, or a LAG for day D+1)
    df = df.merge(revenue, on=["vehicle_id", "date"], how="left")

    # Sort for correct lag computation
    df = df.sort_values(["vehicle_id", "date"]).reset_index(drop=True)

    # Lag features: shift within each vehicle (shift(1) gives previous day's value)
    for col in ["daily_revenue", "speed_mean", "soc_mean", "total_distance_km"]:
        lag_col = f"prev_day_{col}" if col != "daily_revenue" else "prev_day_revenue"
        df[lag_col] = df.groupby("vehicle_id")[col].shift(1)

    # Rolling 3-day average revenue (ending on the previous day)
    df["rolling_3d_avg_revenue"] = (
        df.groupby("vehicle_id")["daily_revenue"]
        .transform(lambda s: s.shift(1).rolling(window=3, min_periods=1).mean())
    )

    # Expanding mean revenue — cumulative average of ALL prior days for this vehicle.
    # This is the strongest feature: captures each vehicle's baseline earning level
    # without leaking future data (shift(1) + expanding uses only past).
    df["expanding_mean_revenue"] = (
        df.groupby("vehicle_id")["daily_revenue"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )

    # Revenue volatility — rolling std captures how stable a vehicle's earnings are.
    df["revenue_volatility"] = (
        df.groupby("vehicle_id")["daily_revenue"]
        .transform(lambda s: s.shift(1).rolling(window=3, min_periods=2).std())
    )

    # Revenue deviation from vehicle mean — how far was yesterday from this
    # vehicle's average? Captures mean-reversion tendency.
    df["prev_revenue_deviation"] = df["prev_day_revenue"] - df["expanding_mean_revenue"]

    return df


def create_prediction_dataset(
    telemetry_clean: pd.DataFrame, revenue_clean: pd.DataFrame
) -> pd.DataFrame:
    """Full feature engineering pipeline.

    Creates a dataset where each row represents (vehicle_id, date) with:
    - Telemetry features aggregated from that day
    - Temporal features
    - Lag features from previous days
    - Target: next_day_revenue (revenue on date + 1)

    Rows where target or lag features are unavailable (first day, last day) are dropped.
    """
    # Step 1: Aggregate hourly → daily
    daily = aggregate_daily_features(telemetry_clean)

    # Step 2: Add temporal features
    daily = add_temporal_features(daily)

    # Step 3: Add lag features (merges revenue)
    daily = add_lag_features(daily, revenue_clean)

    # Step 4: Create the target variable — next day's revenue
    # For each row on day D, target = revenue on day D+1
    daily = daily.sort_values(["vehicle_id", "date"]).reset_index(drop=True)
    daily["next_day_revenue"] = daily.groupby("vehicle_id")["daily_revenue"].shift(-1)

    # Step 5: Drop rows where we can't compute lag features or target
    # First day has no lag features; last day has no target
    daily = daily.dropna(subset=["next_day_revenue", "prev_day_revenue"]).reset_index(
        drop=True
    )

    return daily


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the list of feature columns (excluding identifiers, dates, and target)."""
    exclude = {"vehicle_id", "date", "daily_revenue", "next_day_revenue"}
    return [c for c in df.columns if c not in exclude]


def get_recommended_features() -> list[str]:
    """Return the optimal minimal feature set (5 features) for prediction.

    Selected by feature-importance analysis (RF + GB both assign >0.15
    importance to each). With ~450 training samples and near-zero
    telemetry-revenue correlation, these 5 capture ~90% of total model
    importance while minimising overfitting on noise.
    """
    return [
        "prev_day_revenue",
        "total_distance_km",
        "soc_std",
        "temp_mean",
        "expanding_mean_revenue",
    ]
