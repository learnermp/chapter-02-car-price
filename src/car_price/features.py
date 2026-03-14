"""Feature engineering utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BASE_FEATURES


def prepare_X(df: pd.DataFrame, base_features: list[str] | None = None) -> np.ndarray:
    """Prepare feature matrix for linear regression.

    This function mirrors the feature engineering steps in the notebook:
    - selects a base set of numeric columns
    - adds an "age" feature computed from the year
    - encodes some categorical columns with one-hot indicator columns
    """

    df = df.copy()

    if base_features is None:
        base_features = BASE_FEATURES.copy()

    # add a simple derived feature
    df["age"] = 2017 - df["year"]
    base_features = base_features + ["age"]

    # binary flags for number of doors
    for v in [2, 3, 4]:
        feature = f"num_doors_{v}"
        df[feature] = (df["number_of_doors"] == v).astype(int)
        base_features.append(feature)

    # a few common makes (others are implicitly encoded as zeros)
    for v in ["chevrolet", "ford", "volkswagen", "toyota", "dodge"]:
        feature = f"is_make_{v}"
        df[feature] = (df["make"] == v).astype(int)
        base_features.append(feature)

    # common fuel types
    for v in [
        "regular_unleaded",
        "premium_unleaded_(required)",
        "premium_unleaded_(recommended)",
        "flex-fuel_(unleaded/e85)",
    ]:
        feature = f"is_type_{v}"
        df[feature] = (df["engine_fuel_type"] == v).astype(int)
        base_features.append(feature)

    # common transmission types
    for v in ["automatic", "manual", "automated_manual"]:
        feature = f"is_transmission_{v}"
        df[feature] = (df["transmission_type"] == v).astype(int)
        base_features.append(feature)

    # common drive types
    for v in ["front_wheel_drive", "rear_wheel_drive", "all_wheel_drive", "four_wheel_drive"]:
        feature = f"is_driven_wheels_{v}"
        df[feature] = (df["driven_wheels"] == v).astype(int)
        base_features.append(feature)

    # market category / vehicle size / style
    for v in ["crossover", "flex_fuel", "luxury", "luxury,performance", "hatchback"]:
        feature = f"is_market_category_{v}"
        df[feature] = (df["market_category"] == v).astype(int)
        base_features.append(feature)

    for v in ["compact", "midsize", "large"]:
        feature = f"is_vehicle_size_{v}"
        df[feature] = (df["vehicle_size"] == v).astype(int)
        base_features.append(feature)

    for v in ["sedan", "4dr_suv", "coupe", "convertible", "4dr_hatchback"]:
        feature = f"is_vehicle_style_{v}"
        df[feature] = (df["vehicle_style"] == v).astype(int)
        base_features.append(feature)

    df_num = df[base_features].copy()
    df_num = df_num.fillna(0)
    X = df_num.values

    return X
