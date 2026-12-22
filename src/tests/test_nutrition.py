"""Estimate for one dish: portion scaling, missing portions are not guessed, and the page gets the same table."""

import json

import pytest

from src import nutrition as n
from src.paths import FOODS_JSON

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


def test_page_table_is_current_and_traceable(tmp_path):
    """foods.json has every dish with a link to its source, and a missing portion stays empty."""
    assert n.write_page_table(tmp_path / "foods.json").read_bytes() == FOODS_JSON.read_bytes()
    page = json.loads(FOODS_JSON.read_text(encoding="utf-8"))
    foods = {f["class_id"]: f for f in page["foods"]}
    assert page["range"] == [n.RANGE_LOW, n.RANGE_HIGH] and foods.keys() == FOODS.keys()
    assert all(f["nutrition"]["links"] and all(u.startswith("https://") for u in f["nutrition"]["links"]) for f in foods.values())
    assert foods["takoyaki"]["portion_g"] is None
