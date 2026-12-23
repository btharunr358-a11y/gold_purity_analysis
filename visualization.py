"""
visualization.py
----------------
Visualize Gold Purity Analysis Dataset
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ==========================================
# Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent


dataset_path = (
    BASE_DIR /
    "datasets" /
    "dataset.csv"
)



# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv(dataset_path)


print(df.head())



# ==========================================
# 1. Karat Distribution
# ==========================================

plt.figure(figsize=(8,5))


df["Karat"].value_counts().sort_index().plot(
    kind="bar"
)


plt.xlabel("Gold Karat")

plt.ylabel("Number of Samples")

plt.title(
    "Gold Karat Distribution"
)


plt.grid(
    axis="y"
)


plt.show()



# ==========================================
# 2. Resistance vs Karat
# ==========================================

plt.figure(figsize=(8,5))


plt.scatter(

    df["Karat"],

    df["Resistance_Ohm"]

)


plt.xlabel(
    "Gold Karat"
)


plt.ylabel(
    "Resistance (Ohm)"
)


plt.title(
    "Resistance Variation with Gold Purity"
)


plt.grid()


plt.show()



# ==========================================
# 3. Voltage vs Current
# ==========================================

plt.figure(figsize=(8,5))


plt.scatter(

    df["Voltage_V"],

    df["Current_A"]

)


plt.xlabel(
    "Voltage (V)"
)


plt.ylabel(
    "Current (A)"
)


plt.title(
    "Voltage vs Current Relationship"
)


plt.grid()


plt.show()



# ==========================================
# 4. Length vs Purity
# ==========================================

purity_table = {

    10:41.7,

    14:58.3,

    16:66.7,

    18:75.0,

    20:83.3,

    22:91.7,

    24:99.9

}


df["Purity"] = df["Karat"].map(
    purity_table
)



plt.figure(figsize=(8,5))


plt.scatter(

    df["Length_m"],

    df["Purity"]

)


plt.xlabel(
    "Length (m)"
)


plt.ylabel(
    "Gold Purity (%)"
)


plt.title(
    "Length vs Gold Purity"
)


plt.grid()


plt.show()



# ==========================================
# 5. Feature Correlation
# ==========================================


plt.figure(figsize=(8,6))


corr = df.corr(
    numeric_only=True
)


plt.imshow(
    corr
)


plt.colorbar()


plt.xticks(
    range(len(corr.columns)),
    corr.columns,
    rotation=90
)


plt.yticks(
    range(len(corr.columns)),
    corr.columns
)


plt.title(
    "Feature Correlation Matrix"
)


plt.tight_layout()


plt.show()



print(
    "Visualization Completed"
)