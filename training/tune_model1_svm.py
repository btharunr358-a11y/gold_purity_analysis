from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

dataset_path = (
    BASE_DIR
    / "datasets"
    / "Metal_RGB_Dataset_1000_Samples.xlsx"
)

model_path = (
    BASE_DIR
    / "models"
    / "tuned_metal_svm.pkl"
)

# ==========================================
# LOAD DATA
# ==========================================

print("\n====================================")
print("       MODEL 1 - METAL DETECTION")
print("====================================")

dataset = pd.read_excel(dataset_path)

X = dataset[["R", "G", "B"]]
y = dataset["Metal"]

print("Dataset:", dataset.shape)
print("Classes:", y.nunique())

# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))

# ==========================================
# SVM PIPELINE
# ==========================================

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC())
])

# ==========================================
# PARAMETERS TO TEST
# ==========================================

param_grid = {
    "svm__C": [0.1, 1, 10, 50, 100, 200],
    "svm__gamma": ["scale", 0.001, 0.01, 0.1, 1],
    "svm__kernel": ["rbf", "linear"]
}

# ==========================================
# GRID SEARCH
# ==========================================

print("\n====================================")
print("       TUNING SVM")
print("====================================")

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)

grid.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid.best_params_)

print(
    f"\nBest Cross-Validation Accuracy: "
    f"{grid.best_score_ * 100:.2f}%"
)

# ==========================================
# TEST BEST MODEL
# ==========================================

best_model = grid.best_estimator_

y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

print("\n====================================")
print("       FINAL TEST RESULTS")
print("====================================")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# ==========================================
# SAVE MODEL
# ==========================================

model_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    best_model,
    model_path
)

print("\n====================================")
print("MODEL SAVED")
print("====================================")

print("Model:", model_path)