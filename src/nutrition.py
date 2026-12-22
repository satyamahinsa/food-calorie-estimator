"""Portion x nutrition per 100 g. The table is built by src/nutrition101.py; the page gets it as foods.json."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

from src.paths import FOODS_CSV, FOODS_JSON

# kcal range = 0.7 to 1.3 times the chosen portion. A design assumption, not a measurement.
RANGE_LOW, RANGE_HIGH = 0.7, 1.3
ATWATER_TOLERANCE = 0.15
SECOND_SOURCE_TOLERANCE = 0.25
SOURCES = {"fndds": "USDA FoodData Central", "ciqual": "ANSES-CIQUAL 2020", "cnf": "Health Canada", "mext": "MEXT Japan"}
NUTRIENTS = ("kcal_per_100g", "protein_g", "fat_g", "carb_g")


@dataclass(frozen=True)
class Food:
    """One dish: nutrition per 100 g, the usual portion (grams), and `meta` = the full food101.csv row."""

    cls: str
    name: str
    per_100g: dict
    portion_g: float | None  # None when there is no written source
    meta: dict


def load_foods(path: Path = FOODS_CSV) -> dict[str, Food]:
    """Every dish in the nutrition table, keyed by its Food-101 class name."""
    with open(path, encoding="utf-8", newline="") as f:
        return {
            r["class"]: Food(cls=r["class"], name=r["name_en"], per_100g={k: float(r[k]) for k in NUTRIENTS},
                             portion_g=float(r["portion_g"]) if r["portion_g"] else None, meta=r)
            for r in csv.DictReader(f)
        }


def estimate(food: Food, grams: float | None = None) -> dict | None:
    """The estimate for one dish. None when it has no portion yet."""
    grams = food.portion_g if grams is None else grams
    if grams is None:
        return None
    if grams < 0:
        raise ValueError("grams cannot be negative")
    f = grams / 100
    kcal = food.per_100g["kcal_per_100g"] * f
    return {
        "grams": grams,
        "kcal": kcal,
        "kcal_low": kcal * RANGE_LOW,
        "kcal_high": kcal * RANGE_HIGH,
        "protein_g": food.per_100g["protein_g"] * f,
        "fat_g": food.per_100g["fat_g"] * f,
        "carb_g": food.per_100g["carb_g"] * f,
    }


def page_entry(food: Food) -> dict:
    """One dish for the page: values per 100 g, the usual portion, and a traceable source."""
    m = food.meta
    source = SOURCES[m["source"]]
    if m["source"] == "ciqual":  # the CIQUAL site has no link per entry, so its code is shown too
        source += f", code {m['source_code']}"
    portion_from, _, portion_url = m["portion_source"].rpartition(": ")
    return {
        "class_id": food.cls, "name": food.name, "per_100g": food.per_100g, "portion_g": food.portion_g, "method": m["method"],
        "nutrition": {"entry": m["source_name"], "source": source, "links": re.findall(r"https?://[^\s;]+", m["source_page"])},
        # Only filled when the portion weight is borrowed from another, similar entry.
        "portion_from": {"entry": portion_from, "link": portion_url} if m["portion_method"] == "analog" else None,
    }


def write_page_table(out: Path = FOODS_JSON) -> Path:
    """Write the nutrition table as the page reads it. Copy the file to the page's folder in the site repo."""
    foods = [json.dumps(page_entry(f), ensure_ascii=False) for f in load_foods().values()]
    text = f'{{\n"range": [{RANGE_LOW}, {RANGE_HIGH}],\n"foods": [\n' + ",\n".join(foods) + "\n]\n}\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    return out


def atwater_kcal(protein_g: float, fat_g: float, carb_g: float) -> float:
    """Energy from macronutrients with the general Atwater factors: 4, 9, 4 kcal per gram."""
    return protein_g * 4 + fat_g * 9 + carb_g * 4


def relative_diff(value: float, reference: float) -> float:
    """Relative difference from `reference` (0.2 = 20 percent above it)."""
    return (value - reference) / reference
