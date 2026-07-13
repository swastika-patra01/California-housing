"""
predict.py — Load the saved Linear Regression model and predict median house
value for a new district.

Usage:
    python predict.py

Edit the `sample` dictionary below with your own feature values, or import
`predict_price()` into another script.
"""
import pickle
import pandas as pd

MODEL_PATH = "house_price_model.pkl"

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]


def load_model(path: str = MODEL_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict_price(model, features: dict) -> float:
    """Return predicted median house value in $100,000s."""
    row = pd.DataFrame([features], columns=FEATURES)
    return float(model.predict(row)[0])


if __name__ == "__main__":
    model = load_model()

    # Example district (feel free to change these values)
    sample = {
        "MedInc": 5.5,        # median income, tens of thousands ($55k)
        "HouseAge": 20.0,     # median house age in the block
        "AveRooms": 6.0,      # average rooms per household
        "AveBedrms": 1.1,     # average bedrooms per household
        "Population": 1200.0, # block population
        "AveOccup": 3.0,      # average household size
        "Latitude": 34.05,    # Los Angeles area
        "Longitude": -118.25,
    }

    predicted = predict_price(model, sample)
    print(f"Predicted median house value: {predicted:.3f} (x $100,000) "
          f"= ${predicted * 100000:,.0f}")
