"""mixed_up: the most common wrong guess per dish."""

import numpy as np

from src.evaluate101 import mixed_up


def test_mixed_up_names_the_most_common_wrong_guess():
    names = ["a", "b", "c"]
    y = np.array([0, 0, 0, 0, 1, 1, 2])
    pred = np.array([0, 1, 2, 2, 1, 1, 0])
    p = np.eye(3)[pred]
    out = mixed_up(p, y, names)
    assert out["a"] == ("c", 2)  # a was called c twice and b once
    assert out["b"] == (None, 0)  # never wrong
    assert out["c"] == ("a", 1)
