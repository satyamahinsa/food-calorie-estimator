"""Preprocessing matches training, and the evaluation measures are computed correctly."""

import numpy as np
import pytest
from PIL import Image

from src import classify as cl
from src import evaluate101 as ev
from src.recognize import preprocess


@pytest.mark.parametrize("size", [(512, 384), (384, 512), (512, 512), (511, 307), (200, 900), (90, 60)])
def test_preprocess_matches_training_transform(size):
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (12, 12, 3), np.uint8)).resize(size, Image.Resampling.BICUBIC)
    want = cl.transforms(224, False)(im).numpy()
    got = preprocess(im, 256, 224, cl.MEAN, cl.STD)[0]
    assert got.shape == want.shape and np.abs(got - want).max() < 1e-5


P = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2], [0.4, 0.35, 0.25], [0.1, 0.3, 0.6]])
Y = np.array([0, 1, 1, 0])  # right, right, wrong (second), wrong (third)


def test_topk_and_confusions():
    assert ev.topk(P, Y, 1).tolist() == [True, True, False, False]
    assert ev.topk(P, Y, 2).tolist() == [True, True, True, False]
    c = ev.confusions(P, Y, ["a", "b", "c"])
    assert {(r.a, r.b, r.photos) for r in c.itertuples()} == {("a", "b", 1), ("a", "c", 1)}


def test_per_class_and_coverage():
    t = ev.per_class(P, Y, ["a", "b", "c"]).set_index("class")
    assert t.loc["a", "recall"] == 0.5 and t.loc["a", "precision"] == 0.5 and t.loc["b", "precision"] == 1
    row = ev.coverage(P, Y, [0.5]).iloc[0]
    assert row["sure"] == 0.75 and row["accuracy_sure"] == pytest.approx(0.6667) and row["accuracy_unsure"] == 0


def test_preprocess_trims_extreme_strip():
    """A 8000x2 strip is trimmed around the center before resizing, so it never becomes a huge image."""
    from src.recognize import MAX_RATIO

    out = preprocess(Image.new("RGB", (8000, 2), "orange"), 256, 224, [0.5] * 3, [0.5] * 3)
    assert out.shape == (1, 3, 224, 224) and MAX_RATIO == 5
