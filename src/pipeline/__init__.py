"""ML pipeline for next-day vehicle revenue prediction.

Public API:
    Data cleaning: load_telemetry, load_revenue, clean_telemetry, clean_revenue, load_and_clean
    Feature engineering: create_prediction_dataset, get_feature_columns, get_recommended_features
    Model building: train_all_models, get_default_split, time_based_split
    Evaluation: evaluate_all_models, generate_report, get_feature_importance
"""

from .data_cleaning import (
    clean_revenue,
    clean_telemetry,
    load_and_clean,
    load_revenue,
    load_telemetry,
)
from .evaluation import (
    evaluate_all_models,
    generate_report,
    get_feature_importance,
)
from .feature_engineering import (
    create_prediction_dataset,
    get_feature_columns,
    get_recommended_features,
)
from .model import (
    get_default_split,
    time_based_split,
    train_all_models,
)

__all__ = [
    "load_telemetry",
    "load_revenue",
    "clean_telemetry",
    "clean_revenue",
    "load_and_clean",
    "create_prediction_dataset",
    "get_feature_columns",
    "get_recommended_features",
    "train_all_models",
    "get_default_split",
    "time_based_split",
    "evaluate_all_models",
    "generate_report",
    "get_feature_importance",
]
