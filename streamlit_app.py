"""Streamlit web app for car price prediction."""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Add src to path for imports
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))

from car_price.features import prepare_X


def load_model(model_path: str):
    """Load the trained model."""
    with open(model_path, "rb") as f:
        return pickle.load(f)


def main():
    st.title("🚗 Car Price Prediction App")
    st.markdown("Predict the price of a car based on its features using linear regression.")

    # Load model
    model_path = "artifacts/model.pkl"
    try:
        model = load_model(model_path)
        st.success("Model loaded successfully!")
    except FileNotFoundError:
        st.error(f"Model not found at {model_path}. Please run the training pipeline first.")
        return

    st.header("Enter Car Features")

    # Input fields for car features
    # Based on the features used in the model
    col1, col2 = st.columns(2)

    with col1:
        engine_hp = st.number_input("Engine HP", min_value=0, value=200)
        engine_cylinders = st.number_input("Engine Cylinders", min_value=0, value=4)
        highway_mpg = st.number_input("Highway MPG", min_value=0, value=25)
        city_mpg = st.number_input("City MPG", min_value=0, value=20)
        popularity = st.number_input("Popularity", min_value=0, value=1000)

    with col2:
        year = st.number_input("Year", min_value=1900, max_value=2025, value=2015)
        number_of_doors = st.selectbox("Number of Doors", [2, 3, 4], index=2)
        make = st.selectbox("Make", [
            "chevrolet", "ford", "volkswagen", "toyota", "dodge", "bmw", "honda", "nissan", "audi", "acura"
        ], index=0)
        engine_fuel_type = st.selectbox("Engine Fuel Type", [
            "regular_unleaded", "premium_unleaded_(required)", "premium_unleaded_(recommended)", "flex-fuel_(unleaded/e85)"
        ], index=0)
        transmission_type = st.selectbox("Transmission Type", ["automatic", "manual", "automated_manual"], index=0)

    # Additional categorical features
    driven_wheels = st.selectbox("Driven Wheels", [
        "front_wheel_drive", "rear_wheel_drive", "all_wheel_drive", "four_wheel_drive"
    ], index=0)
    market_category = st.selectbox("Market Category", [
        "crossover", "flex_fuel", "luxury", "luxury,performance", "hatchback", "other"
    ], index=0)
    vehicle_size = st.selectbox("Vehicle Size", ["compact", "midsize", "large"], index=1)
    vehicle_style = st.selectbox("Vehicle Style", [
        "sedan", "4dr_suv", "coupe", "convertible", "4dr_hatchback", "wagon"
    ], index=0)

    # Predict button
    if st.button("Predict Price"):
        # Create a dataframe from inputs
        input_data = {
            "engine_hp": [engine_hp],
            "engine_cylinders": [engine_cylinders],
            "highway_mpg": [highway_mpg],
            "city_mpg": [city_mpg],
            "popularity": [popularity],
            "year": [year],
            "number_of_doors": [number_of_doors],
            "make": [make],
            "engine_fuel_type": [engine_fuel_type],
            "transmission_type": [transmission_type],
            "driven_wheels": [driven_wheels],
            "market_category": [market_category],
            "vehicle_size": [vehicle_size],
            "vehicle_style": [vehicle_style],
        }

        df_input = pd.DataFrame(input_data)

        # Prepare features
        X = prepare_X(df_input)

        # Predict
        w_0 = model["w_0"]
        w = model["w"]
        y_pred_log = w_0 + X.dot(w)
        y_pred = np.expm1(y_pred_log)  # Convert back from log scale

        st.success(f"Predicted Price: ${y_pred[0]:,.2f}")


if __name__ == "__main__":
    main()
