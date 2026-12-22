"""Estimate for one dish: portion scaling, missing portions are not guessed, and totals skip what is not counted."""

import pytest

from src import nutrition as n

FOODS = n.load_foods()


def test_estimate_scales_with_portion():
    pizza = FOODS["pizza"]
    one, half = n.estimate(pizza), n.estimate(pizza, pizza.portion_g / 2)
    assert one["kcal"] == pytest.approx(pizza.per_100g["kcal_per_100g"] * pizza.portion_g / 100)
    assert half["kcal"] == pytest.approx(one["kcal"] / 2)
    assert one["kcal_low"] == pytest.approx(one["kcal"] * 0.7)
    assert one["kcal_high"] == pytest.approx(one["kcal"] * 1.3)


def test_unknown_portion_is_not_guessed():
    assert n.estimate(FOODS["takoyaki"]) is None
    assert n.estimate(FOODS["takoyaki"], 50)["grams"] == 50


def test_negative_grams_rejected():
    with pytest.raises(ValueError):
        n.estimate(FOODS["pizza"], -1)


def test_total_skips_uncounted():
    a, b = n.estimate(FOODS["pizza"]), n.estimate(FOODS["ramen"])
    assert n.total([a, None, b])["kcal"] == pytest.approx(a["kcal"] + b["kcal"])
