"""
train_variant_classifier.py
---------------------------
Train the Gold Variant Detection Model
"""

from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# Project Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

dataset_path = BASE_DIR / "datasets" / "Gold_RGB_Variants_1000_Samples.xlsx"
model_path = BASE_DIR / "models" / "variant_classifier.pkl"

# ==========================================
# Load Dataset
# ==========================================

dataset = pd.read_excel(dataset_path)

print("\n====================================")
print("   GOLD VARIANT DATASET")
print("====================================")
print(dataset.head())

# ==========================================
# Features & Target
# ==========================================

X = dataset[["R", "G", "B"]]
y = dataset["Gold_Variant"]

# ==========================================
# Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"\nTraining Samples : {len(X_train)}")
print(f"Testing Samples  : {len(X_test)}")

# ==========================================
# Train Model
# ==========================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================
# Prediction
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# Accuracy
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n====================================")
print(" GOLD VARIANT MODEL")
print("====================================")

print(f"\nAccuracy : {accuracy * 100:.2f}%")

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

# ==========================================
# Confusion Matrix
# ==========================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix\n")
print(cm)

# ==========================================
# Save Model
# ==========================================

model_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, model_path)

print("\n====================================")
print("MODEL SAVED SUCCESSFULLY")
print("====================================")
print(f"Model Location : {model_path}")