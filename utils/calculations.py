"""
calculations.py
----------------
Utility functions for electrical calculations,
gold purity conversions, karat calculation,
and alloy classification.
"""


# =========================================
# RESISTANCE
# =========================================

def calculate_resistance(voltage, current):

    if current == 0:
        raise ValueError("Current cannot be zero.")

    return voltage / current


# =========================================
# KARAT TO PURITY
# =========================================

def karat_to_purity(karat):

    purity_table = {
        24: 99.9,
        22: 91.7,
        20: 83.3,
        18: 75.0,
        16: 66.7,
        14: 58.3,
        10: 41.7
    }

    return purity_table.get(karat, None)


# =========================================
# PURITY TO KARAT
# =========================================

def purity_to_karat(purity):

    return round((purity / 100) * 24)


# =========================================
# CALCULATE KARAT
# =========================================

def calculate_karat(purity):

    return round((purity / 100) * 24)


# =========================================
# ALLOY CLASSIFICATION
# =========================================

def classify_alloy(karat):

    alloy_table = {
        24: "Pure Gold",
        22: "Gold–Copper Alloy",
        20: "Gold–Silver Alloy",
        18: "Gold–Copper–Silver Alloy",
        16: "Gold–Copper–Nickel Alloy",
        14: "Gold–Silver–Copper Alloy",
        10: "Low Purity Gold Alloy"
    }

    return alloy_table.get(
        karat,
        "Unknown Alloy"
    )


# =========================================
# COMPOSITION
# =========================================

def estimate_composition(karat):

    purity = karat_to_purity(karat)

    if purity is None:
        return None, None

    gold_percentage = purity

    copper_percentage = round(
        100 - purity,
        1
    )

    return gold_percentage, copper_percentage