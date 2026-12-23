import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================================
# 1. LOAD DATASET
# ==========================================================

dataset_path = "../datasets/dataset.csv"

df = pd.read_csv(dataset_path)

print("\n==============================================")
print("        FINAL GOLD KARAT MODEL - MODEL 3")
print("==============================================")

print("\nDataset Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())


# ==========================================================
# 2. FEATURES
# ==========================================================

features = [
    "Length_m",
    "Area_m2",
    "Current_A",
    "Voltage_V",
    "Resistance_Ohm"
]

target = "Karat"

data = df[features + [target]].copy()


# ==========================================================
# 3. CLEAN DATA
# ==========================================================

data = data.dropna()

data[target] = (
    data[target]
    .astype(str)
    .str.replace("K", "", regex=False)
    .astype(float)
    .astype(int)
)


# ==========================================================
# 4. DATASET INFORMATION
# ==========================================================

print("\n==============================================")
print("           KARAT DISTRIBUTION")
print("==============================================")

print(
    data[target]
    .value_counts()
    .sort_index()
)


# ==========================================================
# 5. ELECTRICAL RANGE
# ==========================================================

print("\n==============================================")
print("       RESISTANCE RANGE BY KARAT")
print("==============================================")

for karat in sorted(data[target].unique()):

    subset = data[data[target] == karat]

    print(
        f"{karat}K : "
        f"{subset['Resistance_Ohm'].min():.3f}"
        f" - "
        f"{subset['Resistance_Ohm'].max():.3f} Ohm"
    )


# ==========================================================
# 6. FEATURES AND TARGET
# ==========================================================

X = data[features]

y = data[target]


# ==========================================================
# 7. TRAIN / TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\n==============================================")
print("              DATA SPLIT")
print("==============================================")

print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))


# ==========================================================
# 8. RANDOM FOREST
# ==========================================================

model = RandomForestClassifier(
    n_estimators=500,
    random_state=42,
    class_weight="balanced"
)


# ==========================================================
# 9. TRAIN
# ==========================================================

print("\n==============================================")
print("             MODEL TRAINING")
print("==============================================")

model.fit(
    X_train,
    y_train
)

print("Random Forest training completed!")


# ==========================================================
# 10. TEST MODEL
# ==========================================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)


print("\n==============================================")
print("             MODEL PERFORMANCE")
print("==============================================")

print(
    "Accuracy:",
    round(accuracy * 100, 2),
    "%"
)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# ==========================================================
# 11. FEATURE IMPORTANCE
# ==========================================================

print("\n==============================================")
print("          FEATURE IMPORTANCE")
print("==============================================")

importance = pd.DataFrame({

    "Feature": features,

    "Importance":
        model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance)


# ==========================================================
# 12. TEST ACTUAL DATASET SAMPLES
# ==========================================================

print("\n==============================================")
print("       ACTUAL DATASET SAMPLE TEST")
print("==============================================")


for karat in sorted(data[target].unique()):

    # Select the first actual sample
    # belonging to this karat

    sample_row = data[
        data[target] == karat
    ].iloc[0]

    sample = pd.DataFrame(
        [[
            sample_row["Length_m"],
            sample_row["Area_m2"],
            sample_row["Current_A"],
            sample_row["Voltage_V"],
            sample_row["Resistance_Ohm"]
        ]],
        columns=features
    )

    prediction = model.predict(
        sample
    )[0]

    print(
        f"{karat}K actual sample"
        f" → Predicted: {int(prediction)}K"
    )


# ==========================================================
# 13. TEST CENTER VALUES
# ==========================================================

print("\n==============================================")
print("        REPRESENTATIVE KARAT TEST")
print("==============================================")


representative_samples = {}

for karat in sorted(data[target].unique()):

    subset = data[
        data[target] == karat
    ]

    # Select sample closest to the
    # median electrical values

    median_values = subset[features].median()

    distances = (
        (subset[features] - median_values)
        .abs()
        .sum(axis=1)
    )

    representative_samples[karat] = (
        subset.loc[distances.idxmin()]
    )


for karat, row in representative_samples.items():

    sample = pd.DataFrame(
        [[
            row["Length_m"],
            row["Area_m2"],
            row["Current_A"],
            row["Voltage_V"],
            row["Resistance_Ohm"]
        ]],
        columns=features
    )

    prediction = model.predict(
        sample
    )[0]

    print(
        f"{karat}K representative sample"
        f" → Predicted: {int(prediction)}K"
    )


# ==========================================================
# 14. SAVE MODEL
# ==========================================================

os.makedirs(
    "../models",
    exist_ok=True
)

model_path = "../models/purity_model.pkl"

joblib.dump(
    model,
    model_path
)


# ==========================================================
# 15. SAVE MODEL INFORMATION
# ==========================================================

model_info = {

    "model": "Random Forest Classifier",

    "accuracy": float(accuracy),

    "features": features,

    "target": target,

    "karat_classes":
        sorted(data[target].unique())

}

joblib.dump(
    model_info,
    "../models/purity_model_info.pkl"
)


# ==========================================================
# 16. FINAL RESULT
# ==========================================================

print("\n==============================================")
print("             MODEL 3 COMPLETED")
print("==============================================")

print(
    "Model      : Random Forest Classifier"
)

print(
    "Accuracy   :",
    round(accuracy * 100, 2),
    "%"
)

print(
    "Model saved:",
    model_path
)

print(
    "\nModel 3 = Electrical Measurements → Karat"
)

print("\n==============================================")