"""Project folder locations, used by every module so the code holds no absolute paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
RAW_NUTRITION = RAW / "nutrition"
PROCESSED = ROOT / "data" / "processed"
CONFIGS = ROOT / "configs"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"
FOODS_CSV = ROOT / "data" / "nutrition" / "food101.csv"
FOODS_JSON = FOODS_CSV.with_name("foods.json")  # the same table as the page reads it
FOOD101_SPLIT = CONFIGS / "food101_split.json"  # validation and dropped photos; used locally and in the Kaggle notebook
