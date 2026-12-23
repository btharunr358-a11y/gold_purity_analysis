"""
display.py
-----------
Displays the final gold purity analysis.
"""

def display_result(
    metal,
    color,
    rgb,
    hex_color,
    variant,
    length,
    area,
    voltage,
    current,
    resistance,
    purity,
    karat,
    gold_percentage,
    copper_percentage,
    alloy,
    confidence
):
    """
    Display the final gold purity analysis.
    """

    print("\n=========================================")
    print("        GOLD PURITY ANALYSIS")
    print("=========================================\n")

    print(f"Metal Detected       : {metal}")
    print()

    print(f"Detected Color       : {color}")
    print(f"RGB Values           : {rgb}")
    print(f"Hex Color            : {hex_color}")
    print()

    print(f"Gold Variant         : {variant}")
    print()

    print(f"Length               : {length:.4f} m")
    print(f"Area                 : {area:.2E} m²")
    print()

    print(f"Voltage              : {voltage:.4f} V")
    print(f"Current              : {current:.4f} A")
    print(f"Resistance           : {resistance:.4f} Ω")
    print()

    print(f"Estimated Purity     : {purity:.1f} %")
    print(f"Estimated Karat      : {karat}K")
    print()

    print(f"Gold Composition     : {gold_percentage:.1f} %")
    print(f"Copper Composition   : {copper_percentage:.1f} %")
    print()

    print(f"Alloy Classification : {alloy}")
    print()

    print(f"Prediction Confidence: {confidence:.2f} %")

    print("\n=========================================")