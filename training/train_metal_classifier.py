"""
train_metal_classifier.py
-------------------------
Train the Metal Detection Model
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

dataset_path = BASE_DIR / "datasets" / "Metal_RGB_Dataset_1000_Samples.xlsx"
model_path = BASE_DIR / "models" / "metal_classifier.pkl"

# ==========================================
# Load Dataset
# ==========================================

dataset = pd.read_excel(dataset_path)

print("\n====================================")
print("      METAL DATASET")
print("====================================")
print(dataset.head())

# ==========================================
# Features & Target
# ==========================================

X = dataset[["R", "G", "B"]]
y = dataset["Metal"]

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
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================
# Predict
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# Accuracy
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n====================================")
print("   METAL DETECTION MODEL")
print("====================================")

print(f"\nAccuracy : {accuracy * 100:.2f}%")

# ==========================================
# Classification Report
# ==========================================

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