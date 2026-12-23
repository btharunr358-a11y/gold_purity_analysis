"""
prediction.py
--------------
Loads trained machine learning models and
performs predictions.
"""

import joblib
import pandas as pd

# ==========================================
# Load Models
# ==========================================

metal_model = joblib.load("models/metal_classifier.pkl")

purity_model = joblib.load("models/purity_model.pkl")

label_encoder = joblib.load("models/label_encoder.pkl")

try:
    variant_model = joblib.load("models/variant_classifier.pkl")
except:
    variant_model = None


# ==========================================
# Metal Prediction
# ==========================================

def predict_metal(r, g, b):
    """
    Predict the metal using RGB values.
    """

    input_data = pd.DataFrame({
        "R": [r],
        "G": [g],
        "B": [b]
    })

    prediction = metal_model.predict(input_data)[0]

    confidence = metal_model.predict_proba(input_data).max() * 100

    return prediction, confidence


# ==========================================
# Gold Variant Prediction
# ==========================================

def predict_variant(r, g, b):
    """
    Predict the gold variant.
    """

    if variant_model is None:
        return "Unknown", 0.0

    input_data = pd.DataFrame({
        "R": [r],
        "G": [g],
        "B": [b]
    })

    prediction = variant_model.predict(input_data)[0]

    confidence = variant_model.predict_proba(input_data).max() * 100

    return prediction, confidence


# ==========================================
# Purity Prediction
# ==========================================

def predict_purity(length, area, voltage, current, resistance):
    """
    Predict Gold Karat.
    """

    input_data = pd.DataFrame({

        "Length_m": [length],
        "Area_m2": [area],
        "Current_A": [current],
        "Voltage_V": [voltage],
        "Resistance_Ohm": [resistance]

    })

    prediction = purity_model.predict(input_data)

    karat = label_encoder.inverse_transform(prediction)[0]

    confidence = purity_model.predict_proba(input_data).max() * 100

    return int(karat), confidence