"""Configuration constants for the car price prediction project."""

RANDOM_SEED = 2

# how much of the dataset to use for validation/test splits
VAL_SIZE = 0.2
TEST_SIZE = 0.2

# feature subsets used by the baseline solution
BASE_FEATURES = [
    "engine_hp",
    "engine_cylinders",
    "highway_mpg",
    "city_mpg",
    "popularity",
]

# default path to the raw data (relative to repository root)
RAW_DATA_PATH = "data.csv"
