"""Food-101 nutrition table: every class traces to one entry, and the Atwater and portion rules hold."""

import csv

import pytest
import yaml

from src import nutrition101 as n

with open(n.OUT, encoding="utf-8") as _f:
    ROWS = list(csv.DictReader(_f))
SPEC = yaml.safe_load(n.SPEC.read_text(encoding="utf-8"))["classes"]


def test_every_class_has_one_traceable_row():
    assert [r["class"] for r in ROWS] == list(SPEC) and len(ROWS) == 101
    for r in ROWS:
        assert r["source_name"] and r["source_code"] and r["source_page"], r["class"]
        assert float(r["kcal_per_100g"]) > 0


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["class"])
def test_atwater_within_tolerance_or_flagged(row):
    atw = n.atwater_kcal(float(row["protein_g"]), float(row["fat_g"]), float(row["carb_g"]))
    if abs(n.relative_diff(atw, float(row["kcal_per_100g"]))) > n.ATWATER_TOLERANCE:
        assert "atwater" in row["flags"]


def test_missing_portion_is_flagged_and_not_guessed():
    for r in ROWS:
        assert (r["portion_g"] == "") == (r["portion_method"] == "missing") == ("portion_missing" in r["flags"]), r["class"]
    assert {r["class"] for r in ROWS if r["portion_method"] == "missing"} == {"takoyaki"}


def test_proxy_and_recipe_are_flagged():
    for r in ROWS:
        if r["method"] in ("proxy", "recipe"):
            assert r["method"] in r["flags"]


def test_number_reads_table_cells():
    assert n.number("15,2") == 15.2 and n.number("< 0,1") == 0 and n.number("Tr") == 0 and n.number("(0.5)") == 0.5


def test_recipe_weights_parts_by_portion():
    class Fake:
        def get(self, source, code):
            return {1: {"name": "a", "kcal": 100, "protein_g": 10, "fat_g": 0, "carb_g": 0, "portion_g": 100, "ref": "r1"},
                    2: {"name": "b", "kcal": 400, "protein_g": 0, "fat_g": 40, "carb_g": 10, "portion_g": 300, "ref": "r2"}}[code]

    v = n.resolve({"method": "recipe", "parts": [{"source": "fndds", "code": 1}, {"source": "fndds", "code": 2}]}, Fake())
    assert v["portion_g"] == 400 and v["kcal"] == 325 and v["protein_g"] == 2.5 and v["fat_g"] == 30
