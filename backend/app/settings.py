"""Configuration through environment variables; no secrets here."""

import os
from pathlib import Path

from src.paths import MODELS

MODEL_PATH = Path(os.getenv("FOOD_MODEL", MODELS / "classifier.onnx"))
# "onnx" (default) or "fake". The fake mode must be asked for explicitly, never chosen automatically.
RECOGNIZER = os.getenv("FOOD_RECOGNIZER", "onnx")
# Spaces and empty entries are dropped: "a, b" in the environment must not give an origin " b" that never matches.
ALLOWED_ORIGINS = [o.strip() for o in os.getenv(
    "FOOD_ORIGINS",
    "https://satyamahinsa.my.id,https://www.satyamahinsa.my.id,"
    "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
).split(",") if o.strip()]
MAX_BYTES = 8 * 1024 * 1024
TOO_LARGE = f"The maximum file size is {MAX_BYTES // 2**20} MB."
MAX_PIXELS = 40_000_000  # reject decompression bombs before pixels are read
MAX_SIDE = 1280
RATE_LIMIT = int(os.getenv("FOOD_RATE_LIMIT", "20"))  # analyze requests per minute per address
NUTRITION_VERSION = "USDA FNDDS 2021-2023 (October 2024), CIQUAL 2020, Health Canada 2008, MEXT 8th edition"
DATASET_VERSION = "Food-101 (Bossard, Guillaumin, Van Gool, ECCV 2014)"
