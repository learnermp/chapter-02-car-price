"""Data validation using Evidently."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from evidently.core.datasets import ColumnMapping
from evidently.presets import DataDriftPreset, DatasetStats
from evidently import Report

# Allow running this script from the repo root without installing the package.
# This adds `src/` to sys.path so that `import car_price` works.
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))


def main():
    artifacts_dir = Path("artifacts")

    # Load train and val data
    df_train = pd.read_csv(artifacts_dir / "df_train.csv")
    df_val = pd.read_csv(artifacts_dir / "df_val.csv")

    # Define column mapping for Evidently
    column_mapping = ColumnMapping()
    column_mapping.numerical_features = [
        "engine_hp", "engine_cylinders", "highway_mpg", "city_mpg", "popularity", "year"
    ]
    column_mapping.categorical_features = [
        "make", "model", "engine_fuel_type", "transmission_type", "driven_wheels",
        "market_category", "vehicle_size", "vehicle_style"
    ]

    # Data Quality Report for train
    data_quality_report = Report(metrics=[DatasetStats()])
    snapshot_quality = data_quality_report.run(current_data=df_train)
    snapshot_quality.save_html("artifacts/data_quality_train.html")
    print("Data quality report for train saved to artifacts/data_quality_train.html")

    # Data Drift Report between train and val
    data_drift_report = Report(metrics=[DataDriftPreset()])
    snapshot_drift = data_drift_report.run(reference_data=df_train, current_data=df_val)
    snapshot_drift.save_html("artifacts/data_drift_train_val.html")
    print("Data drift report (train vs val) saved to artifacts/data_drift_train_val.html")


if __name__ == "__main__":
    main()
