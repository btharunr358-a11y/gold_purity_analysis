"""
tune_model2_variant.py
----------------------
Model 2 - Gold Variant Classification

Dataset:
Gold_RGB_Variants_1000_Samples.xlsx

Compares and tunes:
1. Random Forest
2. SVM
3. Extra Trees
4. KNN

Keeps the same 80/20 stratified split for fair comparison.
"""

from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

dataset_path = (
    BASE_DIR
    / "datasets"
    / "Gold_RGB_Variants_1000_Samples.xlsx"
)

model_path = (
    BASE_DIR
    / "models"
    / "best_gold_variant_model.pkl"
)


# ==========================================
# LOAD DATASET
# ==========================================

print("\n====================================")
print("     MODEL 2 - GOLD VARIANT")
print("====================================")

dataset = pd.read_excel(dataset_path)

print("\nDataset Shape:", dataset.shape)
print("Columns:", dataset.columns.tolist())

print("\nFirst 5 rows:")
print(dataset.head())


# ==========================================
# DISPLAY CLASS DISTRIBUTION
# ==========================================

print("\n====================================")
print("       CLASS DISTRIBUTION")
print("====================================")

print(dataset.iloc[:, 1].value_counts())


# ==========================================
# FEATURES & TARGET
# ==========================================

# Automatically identify RGB columns
rgb_columns = ["R", "G", "B"]

X = dataset[rgb_columns]

# Target is assumed to be the Gold Variant column
# Change this only if your dataset uses another target name.
possible_targets = [
    "Gold_Variant",
    "Variant",
    "GoldVariant",
    "Karat"
]

target_column = None

for column in possible_targets:
    if column in dataset.columns:
        target_column = column
        break

if target_column is None:

    # Automatically select the first non-RGB/non-ID column
    excluded = {
        "Sample_ID",
        "R",
        "G",
        "B",
        "Hex"
    }

    candidates = [
        col for col in dataset.columns
        if col not in excluded
    ]

    if len(candidates) == 0:
        raise ValueError(
            "Could not identify the target column."
        )

    target_column = candidates[0]

print("\nTarget Column:", target_column)

y = dataset[target_column]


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

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))


# ==========================================
# MODEL 1: RANDOM FOREST
# ==========================================

print("\n====================================")
print("      TUNING RANDOM FOREST")
print("====================================")

rf = RandomForestClassifier(
    random_state=42
)

rf_params = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "max_features": ["sqrt", "log2"]
}

rf_grid = GridSearchCV(
    rf,
    rf_params,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)

rf_best = rf_grid.best_estimator_

rf_pred = rf_best.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_pred
)

print("\nBest Random Forest Parameters:")
print(rf_grid.best_params_)

print(
    f"Random Forest Test Accuracy: "
    f"{rf_accuracy * 100:.2f}%"
)


# ==========================================
# MODEL 2: SVM
# ==========================================

print("\n====================================")
print("           TUNING SVM")
print("====================================")

svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC())
])

svm_params = {
    "svm__C": [0.1, 1, 10, 50, 100],
    "svm__gamma": [
        "scale",
        0.001,
        0.01,
        0.1,
        1
    ],
    "svm__kernel": [
        "rbf",
        "linear"
    ]
}

svm_grid = GridSearchCV(
    svm_pipeline,
    svm_params,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

svm_grid.fit(X_train, y_train)

svm_best = svm_grid.best_estimator_

svm_pred = svm_best.predict(X_test)

svm_accuracy = accuracy_score(
    y_test,
    svm_pred
)

print("\nBest SVM Parameters:")
print(svm_grid.best_params_)

print(
    f"SVM Test Accuracy: "
    f"{svm_accuracy * 100:.2f}%"
)


# ==========================================
# MODEL 3: EXTRA TREES
# ==========================================

print("\n====================================")
print("        TUNING EXTRA TREES")
print("====================================")

et = ExtraTreesClassifier(
    random_state=42
)

et_params = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "max_features": ["sqrt", "log2"]
}

et_grid = GridSearchCV(
    et,
    et_params,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

et_grid.fit(X_train, y_train)

et_best = et_grid.best_estimator_

et_pred = et_best.predict(X_test)

et_accuracy = accuracy_score(
    y_test,
    et_pred
)

print("\nBest Extra Trees Parameters:")
print(et_grid.best_params_)

print(
    f"Extra Trees Test Accuracy: "
    f"{et_accuracy * 100:.2f}%"
)


# ==========================================
# MODEL 4: KNN
# ==========================================

print("\n====================================")
print("           TUNING KNN")
print("====================================")

knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])

knn_params = {
    "knn__n_neighbors": [3, 5, 7, 9, 11],
    "knn__weights": [
        "uniform",
        "distance"
    ],
    "knn__metric": [
        "euclidean",
        "manhattan"
    ]
}

knn_grid = GridSearchCV(
    knn_pipeline,
    knn_params,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

knn_grid.fit(X_train, y_train)

knn_best = knn_grid.best_estimator_

knn_pred = knn_best.predict(X_test)

knn_accuracy = accuracy_score(
    y_test,
    knn_pred
)

print("\nBest KNN Parameters:")
print(knn_grid.best_params_)

print(
    f"KNN Test Accuracy: "
    f"{knn_accuracy * 100:.2f}%"
)


# ==========================================
# SELECT BEST MODEL
# ==========================================

model_results = [
    ("Random Forest", rf_best, rf_pred, rf_accuracy),
    ("SVM", svm_best, svm_pred, svm_accuracy),
    ("Extra Trees", et_best, et_pred, et_accuracy),
    ("KNN", knn_best, knn_pred, knn_accuracy)
]

model_results.sort(
    key=lambda x: x[3],
    reverse=True
)

best_name, best_model, best_pred, best_accuracy = (
    model_results[0]
)


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n====================================")
print("          MODEL COMPARISON")
print("====================================")

for name, _, _, accuracy in model_results:

    print(
        f"{name:<20} "
        f"{accuracy * 100:.2f}%"
    )


print("\n====================================")
print("          BEST MODEL")
print("====================================")

print("Model    :", best_name)
print(
    f"Accuracy : "
    f"{best_accuracy * 100:.2f}%"
)


# ==========================================
# METRICS
# ==========================================

precision = precision_score(
    y_test,
    best_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    best_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test,
    best_pred,
    average="macro",
    zero_division=0
)

print("\nPrecision :", f"{precision * 100:.2f}%")
print("Recall    :", f"{recall * 100:.2f}%")
print("F1 Score  :", f"{f1 * 100:.2f}%")


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\n====================================")
print("      CLASSIFICATION REPORT")
print("====================================")

print(
    classification_report(
        y_test,
        best_pred,
        zero_division=0
    )
)


# ==========================================
# SAVE BEST MODEL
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
print("MODEL SAVED SUCCESSFULLY")
print("====================================")

print("Best Model :", best_name)
print("Model Path :", model_path)