"""Data and ML checks: nutrition table, data split, model outputs, and that published numbers match the raw predictions.

Expected values are recomputed here with plain numpy/csv, never by calling the project's own evaluation code.
"""

import hashlib
import io
import json
import re
import zipfile

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT, needs
from PIL import Image

CSV = ROOT / "data" / "nutrition" / "food101.csv"
META = json.loads((ROOT / "models" / "classifier.json").read_text(encoding="utf-8"))
SPLIT = json.loads((ROOT / "configs" / "food101_split.json").read_text(encoding="utf-8"))
EVAL = json.loads((ROOT / "reports" / "evaluation.json").read_text(encoding="utf-8"))
ZIP = ROOT / "data" / "raw" / "food101" / "food41.zip"
PROCESSED = ROOT / "data" / "processed"
VAL, TEST = (PROCESSED / f"probs_b_convnext_tiny_4bit_{s}.npz" for s in ("val", "test"))
EXECUTED = ROOT / "reports" / "notebooks"


def table() -> pd.DataFrame:
    return pd.read_csv(CSV)


def probs(split: str):
    d = np.load(PROCESSED / f"probs_b_convnext_tiny_4bit_{split}.npz")
    names = META["names"]
    y = np.array([names.index(i.split("/")[0]) for i in d["ids"]])
    return d["p"], y


# ---------- nutrition table ----------

def test_nutrition_table_schema_and_ranges():
    """Every kcal shown must come from a complete, physically possible row (no nulls, no negative or impossible values)."""
    t = table()
    assert len(t) == 101 and t["class"].is_unique
    for c in ("name_en", "source", "source_code", "source_name", "source_page", "method", "portion_method"):
        assert t[c].notna().all() and (t[c].astype(str).str.strip() != "").all(), c
    nums = t[["kcal_per_100g", "protein_g", "fat_g", "carb_g"]]
    assert nums.notna().all().all() and (nums >= 0).all().all()
    assert (t["kcal_per_100g"] <= 900).all()  # pure fat is ~900 kcal per 100 g
    assert ((t["protein_g"] + t["fat_g"] + t["carb_g"]) <= 100.5).all()  # grams per 100 g
    assert set(t["source"]).issubset({"fndds", "ciqual", "cnf", "mext"})
    assert set(t["method"]).issubset({"direct", "proxy", "recipe"})


def test_atwater_recomputed_independently():
    """kcal must agree with 4/9/4 x protein/fat/carbs within 15 %, or the row must be flagged for review."""
    t = table()
    atw = t["protein_g"] * 4 + t["fat_g"] * 9 + t["carb_g"] * 4
    off = ((atw - t["kcal_per_100g"]).abs() / t["kcal_per_100g"]) > 0.15
    flagged = t["flags"].fillna("").str.contains("atwater")
    assert (~off | flagged).all(), t.loc[off & ~flagged, "class"].tolist()


def test_portions_sourced_or_explicitly_missing():
    """A portion is either a positive weight with a written source, or empty and flagged; never guessed."""
    t = table()
    missing = t["portion_g"].isna()
    assert (t.loc[~missing, "portion_g"] > 0).all()
    assert (t.loc[missing, "portion_method"] == "missing").all()
    assert t.loc[missing, "flags"].str.contains("portion_missing").all()
    assert t.loc[~missing, "portion_source"].str.contains(r"https?://").all()
    analog = t["portion_method"] == "analog"
    assert t.loc[analog, "flags"].str.contains("portion_analog").all()


@needs(ROOT / "data" / "raw" / "nutrition")
def test_nutrition_table_rebuilds_identically(tmp_path):
    """Reproducibility: rebuilding from the source files gives the same table, byte for byte."""
    from src import nutrition101

    out = tmp_path / "food101.csv"
    nutrition101.build(out=out)
    assert out.read_bytes() == CSV.read_bytes()


# ---------- data split ----------

@needs(ZIP)
def test_split_has_no_leak_and_balanced_validation():
    """Validation/dropped photos must come only from official training photos, 75 per class, none in test."""
    with zipfile.ZipFile(ZIP) as z:
        train = set(z.read("meta/meta/train.txt").decode().split())
        test = set(z.read("meta/meta/test.txt").decode().split())
    val, drop = set(SPLIT["val"]), set(SPLIT["drop"])
    assert len(train) == 75750 and len(test) == 25250 and not train & test
    assert val <= train and drop <= train and not val & drop
    per_class = pd.Series([i.split("/")[0] for i in val]).value_counts()
    assert len(per_class) == 101 and (per_class == 75).all()
    assert EVAL["train_photos"] == len(train) - len(val) - len(drop)


def test_no_duplicate_pair_crosses_train_and_test():
    """After cleaning, no near-duplicate pair may sit on both sides of the train/test line (leakage)."""
    pairs = pd.read_csv(ROOT / "reports" / "food101_pairs.csv")
    drop = set(SPLIT["drop"])
    kept = pairs[~pairs["id_a"].isin(drop) & ~pairs["id_b"].isin(drop)]
    crossing = kept["split_a"] != kept["split_b"]
    assert crossing.sum() == 0, kept[crossing][["id_a", "id_b"]].head().to_dict("records")


# ---------- model ----------

def test_onnx_outputs_are_probabilities_and_deterministic():
    """Each photo must get 101 probabilities that sum to 1, the same on every call."""
    from src.recognize import Recognizer

    m = Recognizer(ROOT / "models" / "classifier.onnx")
    img = Image.fromarray(np.random.default_rng(3).integers(0, 256, (375, 500, 3), np.uint8))
    a, b = m.probs(img), m.probs(img)
    assert a.shape == (101,) and len(m.names) == 101 and m.names == META["names"]
    assert (a >= 0).all() and abs(float(a.sum()) - 1) < 1e-4
    assert np.array_equal(a, b)
    assert m.threshold == META["threshold"]


def test_model_file_fits_the_page():
    """The page's host refuses files over 25 MiB, and the fingerprint must belong to this file."""
    data = (ROOT / "models" / "classifier.onnx").read_bytes()
    assert len(data) < 25 * 2**20 and hashlib.sha256(data).hexdigest() == META["sha256"]


@needs(ZIP, TEST)
def test_model_agrees_with_cached_test_predictions():
    """The deployed ONNX file must be the one the published numbers came from (spot-check 20 test photos)."""
    from src.recognize import Recognizer

    m = Recognizer(ROOT / "models" / "classifier.onnx")
    d = np.load(TEST)
    idx = np.linspace(0, len(d["ids"]) - 1, 20).astype(int)
    with zipfile.ZipFile(ZIP) as z:
        for i in idx:
            img = Image.open(io.BytesIO(z.read(f"images/{d['ids'][i]}.jpg"))).convert("RGB")
            assert np.allclose(m.probs(img), d["p"][i], atol=1e-3), d["ids"][i]


@needs(VAL)
def test_threshold_is_lowest_reaching_90_percent_on_validation():
    """The 'unsure' threshold must be chosen as documented: lowest value where sure guesses are >= 90 % right."""
    p, y = probs("val")
    conf, right = p.max(1), p.argmax(1) == y
    grid = np.round(np.arange(0.20, 0.901, 0.05), 2)
    ok = [t for t in grid if right[conf >= t].mean() >= 0.90]
    assert META["threshold"] == pytest.approx(min(ok))


# ---------- published numbers ----------

@needs(TEST)
def test_published_test_metrics_match_raw_predictions():
    """Numbers on the page and in the report must equal what the cached test predictions give."""
    p, y = probs("test")
    order = np.argsort(-p, 1)
    topk = lambda k: float((order[:, :k] == y[:, None]).any(1).mean())
    sure = p.max(1) >= META["threshold"]
    right = order[:, 0] == y
    assert EVAL["photos"] == len(y) == 25250
    assert EVAL["top1"] == pytest.approx(topk(1), abs=5e-5)
    assert EVAL["top3"] == pytest.approx(topk(3), abs=5e-5)
    assert EVAL["top5"] == pytest.approx(topk(5), abs=5e-5)
    assert EVAL["sure"] == pytest.approx(sure.mean(), abs=5e-5)
    assert EVAL["accuracy_sure"] == pytest.approx(right[sure].mean(), abs=5e-5)
    assert EVAL["accuracy_unsure"] == pytest.approx(right[~sure].mean(), abs=5e-5)
    assert EVAL["top1_ci"][0] < EVAL["top1"] < EVAL["top1_ci"][1]


def test_readme_numbers_match_evaluation():
    """README claims (accuracy, top three, unsure, sure, hardest dishes) must match the generated results."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    pct = lambda v: f"{v * 100:.1f}"
    for v in (EVAL["top1"], EVAL["top3"], 1 - EVAL["sure"], EVAL["accuracy_sure"]):
        assert f"{pct(v)}%" in text, pct(v)
    per = pd.read_csv(ROOT / "reports" / "test_per_class.csv").sort_values("recall")
    claimed = re.findall(r"([A-Za-z ]+) \((\d+)%\)", text.split("Hardest dishes:**")[1].replace(" and ", " ").split(".")[0])
    for (name, value), row in zip(claimed, per.head(3).itertuples(), strict=True):
        assert name.strip().lower() == row.name.lower() and int(value) == round(row.recall * 100)


# ---------- notebooks ----------

def test_notebooks_clean_and_kaggle_notebook_current():
    """Notebooks are committed without outputs, and the Kaggle notebook embeds the current classify.py and split."""
    import base64
    import gzip

    import nbformat

    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        nb = nbformat.read(path, 4)
        assert all(not c.get("outputs") for c in nb.cells), path.name
    nb = nbformat.read(ROOT / "notebooks" / "03_train_on_kaggle.ipynb", 4)
    code = (ROOT / "src" / "classify.py").read_text(encoding="utf-8")
    assert any(c.source == "%%writefile classify.py\n" + code for c in nb.cells)
    packed = re.search(r'b64decode\("([^"]+)"\)', "\n".join(c.source for c in nb.cells)).group(1)
    assert gzip.decompress(base64.b64decode(packed)) == (ROOT / "configs" / "food101_split.json").read_bytes()


@needs(EXECUTED)
def test_executed_notebooks_ran_without_errors():
    """Each local stage (01, 02, 04, 05) must have an executed copy, newer than its source, with no error output."""
    import nbformat

    for stem in ("01_audit_data", "02_clean_and_split", "04_nutrition_mapping", "05_evaluate_and_export"):
        src, run = ROOT / "notebooks" / f"{stem}.ipynb", EXECUTED / f"{stem}.ipynb"
        assert run.exists(), stem
        assert run.stat().st_mtime >= src.stat().st_mtime, f"{stem}: executed copy is older than the source"
        nb = nbformat.read(run, 4)
        errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
        assert not errors, (stem, errors[0].get("ename"))
        assert all(c.get("execution_count") for c in nb.cells if c.cell_type == "code"), stem
