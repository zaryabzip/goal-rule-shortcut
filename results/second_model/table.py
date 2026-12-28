"""Section 7 of the paper, Granite 4.2 8B: python results/second_model/table.py"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reading as T  # noqa: E402

LAYERS = ("layers 18 20 23", "layers 23 25 28", "layers 25 28 30", "layers 32 34 37", "layer 25")
M = ("1/4", "1/2", "1")


if __name__ == "__main__":
    T.further_model("second_model", LAYERS, M, "18 % of the activation norm (one layer alone: 30 %)")
