"""Data loading and splitting utilities."""

from __future__ import annotations

import pandas as pd
import numpy as np

from .config import RAW_DATA_PATH, RANDOM_SEED, VAL_SIZE, TEST_SIZE


def load_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw data from `path` and normalize column names."""

    df = pd.read_csv(path)
    df.columns = df.columns.str.lower().str.replace(" ", "_")

    # normalize string columns (lowercase + underscore)
    string_columns = list(df.dtypes[df.dtypes == "object"].index)
    for col in string_columns:
        df[col] = df[col].str.lower().str.replace(" ", "_")

    return df


def train_val_test_split(
    df: pd.DataFrame,
    random_state: int = RANDOM_SEED,
    val_size: float = VAL_SIZE,
    test_size: float = TEST_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataframe into train/validation/test sets.

    This uses random shuffling (reproducible via `random_state`).
    """

    n = len(df)
    n_val = int(val_size * n)
    n_test = int(test_size * n)
    n_train = n - (n_val + n_test)

    idx = np.arange(n)
    rng = np.random.RandomState(random_state)
    rng.shuffle(idx)

    df_shuffled = df.iloc[idx].reset_index(drop=True)

    df_train = df_shuffled.iloc[:n_train].copy()
    df_val = df_shuffled.iloc[n_train : n_train + n_val].copy()
    df_test = df_shuffled.iloc[n_train + n_val :].copy()

    return df_train, df_val, df_test
