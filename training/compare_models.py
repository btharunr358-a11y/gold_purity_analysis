"""
compare_models.py
-----------------
Compare multiple ML algorithms for Metal Detection
using RGB features from the metal dataset.
"""

from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier
)

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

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
    / "Metal_RGB_Dataset_1000_Samples.xlsx"
)

model_path = BASE_DIR / "models" / "best_metal_classifier.pkl"


# ==========================================
# LOAD DATASET
# ==========================================

print("\n====================================")
print("       LOADING METAL DATASET")
print("====================================")

dataset = pd.read_excel(dataset_path)

print("\nDataset Shape:", dataset.shape)
print("\nColumns:")
print(dataset.columns.tolist())


# ==========================================
# FEATURES & TARGET
# ==========================================

X = dataset[["R", "G", "B"]]
y = dataset["Metal"]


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

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))


# ==========================================
# DEFINE MODELS
# ==========================================

models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            C=10,
            gamma="scale"
        ))
    ]),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(
            n_neighbors=5
        ))
    ]),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        random_state=42
    ),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ])
}


# ==========================================
# TRAIN & COMPARE MODELS
# ==========================================

results = []

best_model = None
best_model_name = None
best_accuracy = 0


print("\n====================================")
print("       MODEL COMPARISON")
print("====================================")


for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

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

    results.append({
        "Model": name,
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1 * 100
    })

    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1 Score  : {f1 * 100:.2f}%")

    # Select best model based on accuracy
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name


# ==========================================
# RESULTS TABLE
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n====================================")
print("          FINAL RESULTS")
print("====================================")

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.2f}".format,
            "Precision": "{:.2f}".format,
            "Recall": "{:.2f}".format,
            "F1 Score": "{:.2f}".format
        }
    )
)


# ==========================================
# BEST MODEL
# ==========================================

print("\n====================================")
print("          BEST MODEL")
print("====================================")

print(f"Model    : {best_model_name}")
print(f"Accuracy : {best_accuracy * 100:.2f}%")


# ==========================================
# DETAILED REPORT FOR BEST MODEL
# ==========================================

best_predictions = best_model.predict(X_test)

print("\n====================================")
print("   BEST MODEL CLASSIFICATION REPORT")
print("====================================")

print(
    classification_report(
        y_test,
        best_predictions,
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

print(f"Best Model : {best_model_name}")
print(f"Model Path : {model_path}")