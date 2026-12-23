import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. LOAD DATASET
# ==========================================

dataset_path = "../datasets/research_grade_gold_copper_dataset_10000.csv"

df = pd.read_csv(dataset_path)

print("\n====================================")
print("     GOLD COMPOSITION DATASET")
print("====================================")

print(df.head())
print("\nDataset Shape:", df.shape)
print("\nColumns:", df.columns.tolist())


# ==========================================
# 2. SELECT FEATURES
# ==========================================

features = [
    "Density",
    "Electrical_MS_m",
    "Thermal_W_mK",
    "Hardness_HV",
    "Reflectance",
    "R",
    "G",
    "B"
]

X = df[features]

# Gold percentage is the target
y_gold = df["Gold_pct"]


# ==========================================
# 3. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_gold,
    test_size=0.20,
    random_state=42
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples :", X_test.shape[0])


# ==========================================
# 4. CREATE MODEL
# ==========================================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)


# ==========================================
# 5. TRAIN MODEL
# ==========================================

model.fit(X_train, y_train)

print("\nComposition model training completed!")


# ==========================================
# 6. PREDICTION
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# 7. EVALUATION
# ==========================================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n====================================")
print("       COMPOSITION MODEL RESULTS")
print("====================================")

print("MAE :", round(mae, 4))
print("MSE :", round(mse, 4))
print("R2  :", round(r2, 4))


# ==========================================
# 8. SAVE MODEL
# ==========================================

os.makedirs("../models", exist_ok=True)

model_path = "../models/composition_model.pkl"

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Location:", model_path)


# ==========================================
# 9. TEST SAMPLE
# ==========================================

sample = pd.DataFrame(
    [[
        17.5,     # Density
        30.0,     # Electrical conductivity
        280.0,    # Thermal conductivity
        80.0,     # Hardness
        85.0,     # Reflectance
        230,      # R
        190,      # G
        80        # B
    ]],
    columns=features
)

predicted_gold = model.predict(sample)[0]

# Keep percentage within valid range
predicted_gold = max(0, min(100, predicted_gold))

predicted_copper = 100 - predicted_gold


print("\n====================================")
print("       TEST COMPOSITION")
print("====================================")

print("Estimated Gold   :", round(predicted_gold, 2), "%")
print("Estimated Copper :", round(predicted_copper, 2), "%")

print("====================================")