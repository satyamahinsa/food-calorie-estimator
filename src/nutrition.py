"""Portion x nutrition per 100 g. Used by the backend; the table is built by src/nutrition101.py."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from src.paths import FOODS_CSV

# kcal range = 0.7 to 1.3 times the chosen portion. A design assumption, not a measurement.
RANGE_LOW, RANGE_HIGH = 0.7, 1.3
ATWATER_TOLERANCE = 0.15
SECOND_SOURCE_TOLERANCE = 0.25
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


def total(items: list[dict | None]) -> dict:
    """The sum of several estimates; dishes without a portion (None) are skipped."""
    keys = ("kcal", "kcal_low", "kcal_high", "protein_g", "fat_g", "carb_g")
    return {k: sum(i[k] for i in items if i) for k in keys}


def atwater_kcal(protein_g: float, fat_g: float, carb_g: float) -> float:
    """Energy from macronutrients with the general Atwater factors: 4, 9, 4 kcal per gram."""
    return protein_g * 4 + fat_g * 9 + carb_g * 4


def relative_diff(value: float, reference: float) -> float:
    """Relative difference from `reference` (0.2 = 20 percent above it)."""
    return (value - reference) / reference
