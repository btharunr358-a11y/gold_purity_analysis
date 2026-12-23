"""
Model 3 - Gold Purity / Karat Prediction
-----------------------------------------
Uses the existing sensor dataset.

Compares:
1. Random Forest
2. Extra Trees
3. SVM
4. KNN
5. Gradient Boosting

Evaluation:
Accuracy
Precision
Recall
F1 Score
MAE
RMSE
R2
"""

from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier
)

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    classification_report
)


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

dataset_path = BASE_DIR / "datasets" / "dataset.csv"

model_path = (
    BASE_DIR
    / "models"
    / "best_purity_model.pkl"
)


# ==========================================
# LOAD DATASET
# ==========================================

print("\n====================================")
print("     MODEL 3 - GOLD PURITY")
print("====================================")

dataset = pd.read_csv(dataset_path)

print("\nDataset Shape:", dataset.shape)

print("\nColumns:")
print(dataset.columns.tolist())

print("\nFirst 5 rows:")
print(dataset.head())


# ==========================================
# FEATURES
# ==========================================

features = [
    "Length_m",
    "Area_m2",
    "Current_A",
    "Voltage_V",
    "Resistance_Ohm"
]

target = "Karat"

X = dataset[features]
y = dataset[target]


# ==========================================
# CLASS DISTRIBUTION
# ==========================================

print("\n====================================")
print("       KARAT DISTRIBUTION")
print("====================================")

print(y.value_counts().sort_index())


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
# RANDOM FOREST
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

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nBest Parameters:")
print(rf_grid.best_params_)

print(
    f"Random Forest Accuracy: "
    f"{rf_accuracy * 100:.2f}%"
)


# ==========================================
# EXTRA TREES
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

et_accuracy = accuracy_score(y_test, et_pred)

print("\nBest Parameters:")
print(et_grid.best_params_)

print(
    f"Extra Trees Accuracy: "
    f"{et_accuracy * 100:.2f}%"
)


# ==========================================
# SVM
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

svm_accuracy = accuracy_score(y_test, svm_pred)

print("\nBest Parameters:")
print(svm_grid.best_params_)

print(
    f"SVM Accuracy: "
    f"{svm_accuracy * 100:.2f}%"
)


# ==========================================
# KNN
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

knn_accuracy = accuracy_score(y_test, knn_pred)

print("\nBest Parameters:")
print(knn_grid.best_params_)

print(
    f"KNN Accuracy: "
    f"{knn_accuracy * 100:.2f}%"
)


# ==========================================
# GRADIENT BOOSTING
# ==========================================

print("\n====================================")
print("      TUNING GRADIENT BOOSTING")
print("====================================")

gb = GradientBoostingClassifier(
    random_state=42
)

gb_params = {
    "n_estimators": [50, 100, 200],
    "learning_rate": [0.03, 0.05, 0.1],
    "max_depth": [2, 3, 5]
}

gb_grid = GridSearchCV(
    gb,
    gb_params,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

gb_grid.fit(X_train, y_train)

gb_best = gb_grid.best_estimator_
gb_pred = gb_best.predict(X_test)

gb_accuracy = accuracy_score(y_test, gb_pred)

print("\nBest Parameters:")
print(gb_grid.best_params_)

print(
    f"Gradient Boosting Accuracy: "
    f"{gb_accuracy * 100:.2f}%"
)


# ==========================================
# COLLECT RESULTS
# ==========================================

results = [
    ("Random Forest", rf_best, rf_pred, rf_accuracy),
    ("Extra Trees", et_best, et_pred, et_accuracy),
    ("SVM", svm_best, svm_pred, svm_accuracy),
    ("KNN", knn_best, knn_pred, knn_accuracy),
    ("Gradient Boosting", gb_best, gb_pred, gb_accuracy)
]

results.sort(
    key=lambda x: x[3],
    reverse=True
)


# ==========================================
# MODEL COMPARISON
# ==========================================

print("\n====================================")
print("          MODEL COMPARISON")
print("====================================")

for name, _, _, accuracy in results:
    print(
        f"{name:<22} "
        f"{accuracy * 100:.2f}%"
    )


# ==========================================
# BEST MODEL
# ==========================================

best_name, best_model, best_pred, best_accuracy = results[0]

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

# ==========================================
# ERROR METRICS
# ==========================================

mae = mean_absolute_error(
    y_test,
    best_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        best_pred
    )
)

r2 = r2_score(
    y_test,
    best_pred
)


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n====================================")
print("          BEST MODEL")
print("====================================")

print("Model    :", best_name)
print(f"Accuracy : {best_accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"F1 Score : {f1 * 100:.2f}%")

print("\nPurity/Karat Error Metrics:")
print(f"MAE  : {mae:.4f} Karat")
print(f"RMSE : {rmse:.4f} Karat")
print(f"R²   : {r2:.4f}")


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
print("MODEL SAVED SUCCESSFULLY")
print("====================================")

print("Best Model :", best_name)
print("Model Path :", model_path)