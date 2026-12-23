"""
color.py
--------
RGB color utility functions.
"""


def rgb_to_hex(R, G, B):

    return "#{:02X}{:02X}{:02X}".format(
        R,
        G,
        B
    )