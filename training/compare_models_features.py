"""
compare_models_features.py
--------------------------
Metal Detection using RGB + HSV + LAB + Colour Ratio Features
"""

from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import cv2

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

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

model_path = (
    BASE_DIR
    / "models"
    / "best_metal_feature_model.pkl"
)


# ==========================================
# LOAD DATASET
# ==========================================

print("\n====================================")
print("       LOADING METAL DATASET")
print("====================================")

dataset = pd.read_excel(dataset_path)

print("Dataset Shape:", dataset.shape)


# ==========================================
# FEATURE ENGINEERING
# ==========================================

def create_features(df):

    features = []

    for _, row in df.iterrows():

        r = float(row["R"])
        g = float(row["G"])
        b = float(row["B"])

        # ------------------------------
        # RGB FEATURES
        # ------------------------------

        rgb = [r, g, b]

        # ------------------------------
        # HSV FEATURES
        # ------------------------------

        rgb_pixel = np.uint8(
            [[[r, g, b]]]
        )

        hsv_pixel = cv2.cvtColor(
            rgb_pixel,
            cv2.COLOR_RGB2HSV
        )[0][0]

        h = float(hsv_pixel[0])
        s = float(hsv_pixel[1])
        v = float(hsv_pixel[2])

        # ------------------------------
        # NORMALIZED RGB
        # ------------------------------

        total = r + g + b + 1e-6

        rn = r / total
        gn = g / total
        bn = b / total

        # ------------------------------
        # RGB RATIOS
        # ------------------------------

        rg_ratio = r / (g + 1e-6)
        rb_ratio = r / (b + 1e-6)
        gb_ratio = g / (b + 1e-6)

        # ------------------------------
        # COLOUR DIFFERENCES
        # ------------------------------

        rg_diff = r - g
        rb_diff = r - b
        gb_diff = g - b

        # ------------------------------
        # BRIGHTNESS
        # ------------------------------

        brightness = (r + g + b) / 3

        features.append([
            r, g, b,
            h, s, v,
            rn, gn, bn,
            rg_ratio,
            rb_ratio,
            gb_ratio,
            rg_diff,
            rb_diff,
            gb_diff,
            brightness
        ])

    return np.array(features)


X = create_features(dataset)

y = dataset["Metal"]


print("\nTotal Features:", X.shape[1])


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

print("Training Samples:", len(X_train))
print("Testing Samples :", len(X_test))


# ==========================================
# MODELS
# ==========================================

models = {

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            C=10,
            gamma="scale"
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        random_state=42
    )
}


# ==========================================
# TRAIN MODELS
# ==========================================

results = []

best_model = None
best_name = None
best_accuracy = 0


print("\n====================================")
print("       FEATURE MODEL COMPARISON")
print("====================================")


for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(
        X_train,
        y_train
    )

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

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

    results.append([
        name,
        accuracy * 100,
        precision * 100,
        recall * 100,
        f1 * 100
    ])

    print(
        f"Accuracy  : {accuracy * 100:.2f}%"
    )

    print(
        f"Precision : {precision * 100:.2f}%"
    )

    print(
        f"Recall    : {recall * 100:.2f}%"
    )

    print(
        f"F1 Score  : {f1 * 100:.2f}%"
    )

    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_model = model
        best_name = name


# ==========================================
# RESULTS
# ==========================================

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]
)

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

print("Model    :", best_name)
print(
    f"Accuracy : {best_accuracy * 100:.2f}%"
)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

best_pred = best_model.predict(X_test)

print("\n====================================")
print("   BEST MODEL CLASSIFICATION REPORT")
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