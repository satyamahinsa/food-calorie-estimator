"""Final report: reports/evaluation.{md,json}, reports/test_per_class.csv, and the failure sheet (local only).

evaluation.json is also copied into the page, so the page holds no hand-typed numbers.
"""

from __future__ import annotations

import filecmp
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from src import compress, nutrition
from src import evaluate101 as ev
from src import food101 as fd
from src.paths import CONFIGS, FIGURES, MODELS, PROCESSED, REPORTS
from src.recognize import Recognizer

BASE = "b_convnext_tiny"  # the chosen experiment
CHOSEN = "b_convnext_tiny_4bit"  # its compressed copy, which the page runs
LABELS = {"a_effnet_b0": "EfficientNet-B0", BASE: "ConvNeXt-Tiny", CHOSEN: "ConvNeXt-Tiny (4-bit)"}
TARGET = 0.90  # minimum accuracy on photos that count as sure
CAUSES = CONFIGS / "failure_causes.yaml"
DISCLAIMER = (
    "**Not measured:** the accuracy of portions (grams) and calories against real weights. No food photo was "
    "weighed in this project, so the calorie numbers are rough estimates that have not been validated."
)


# ---------- Published model and example ----------

def compress_chosen() -> Path:
    """Write the 4-bit copy of the chosen model next to the experiments."""
    out = ev.RUNS / f"{CHOSEN}.onnx"
    compress.store_4bit(ev.RUNS / f"{BASE}.onnx", out)
    meta = json.loads((ev.RUNS / f"{BASE}.json").read_text(encoding="utf-8"))
    out.with_suffix(".json").write_text(json.dumps({**meta, "version": CHOSEN}, indent=1), encoding="utf-8", newline="\n")
    return out


def publish(name: str = CHOSEN) -> float:
    """Copy the chosen model to models/classifier.* and set the threshold from the validation photos."""
    p, y, _ = ev.predict(name, "val")
    c = ev.coverage(p, y)
    threshold = float(c.loc[c["accuracy_sure"] >= TARGET, "threshold"].min())
    src, dst = ev.RUNS / f"{name}.onnx", MODELS / "classifier.onnx"
    if not dst.exists() or not filecmp.cmp(src, dst, shallow=False):  # another model was chosen: replace the weights too
        shutil.copy(src, dst)
    meta = json.loads((ev.RUNS / f"{name}.json").read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256(dst.read_bytes()).hexdigest()  # makes browsers fetch a new model instead of an old copy
    text = json.dumps({**meta, "threshold": threshold, "sha256": fingerprint}, indent=1)
    (MODELS / "classifier.json").write_text(text, encoding="utf-8", newline="\n")
    return threshold


def failures(p: np.ndarray, y: np.ndarray, ids: list[str], names: list[str], n: int = 10) -> list[dict]:
    """The most confident mistakes, one per true class so the examples vary."""
    out, seen = [], set()
    for i in np.argsort(-p.max(1)):
        if p[i].argmax() != y[i] and y[i] not in seen:
            seen.add(y[i])
            out.append({"id": ids[i], "truth": names[y[i]], "guess": names[p[i].argmax()],
                        "confidence": round(float(p[i].max()), 3)})
            if len(out) == n:
                break
    return out


def draw_failures(fails: list[dict], out: Path = FIGURES / "failures.jpg", side: int = 300) -> Path:
    """A local review sheet; not published because the photo license is limited."""
    cells = [(f["id"], f"{i}. label: {f['truth']}\n   guess: {f['guess']} {f['confidence']:.2f}")
             for i, f in enumerate(fails, 1)]
    return fd.photo_sheet(cells, out, cols=5, side=side, caption=34, quality=88)


def write_sample(out: Path = PROCESSED / "sample.jpg") -> Path:
    """One validation photo for page tests on this computer; not published."""
    with zipfile.ZipFile(fd.ZIP) as z:
        fd.read(z, next(i for i in ev.photos("val") if i.startswith("pizza/"))).save(out, quality=92)
    return out


def leaks() -> tuple[int, int]:
    """(duplicate pairs found by the audit, those still split between train/validation and test)."""
    split = json.loads(fd.SPLIT.read_text(encoding="utf-8"))
    drop = set(split["drop"])
    test = set(ev.photos("test"))
    pairs = pd.read_csv(REPORTS / "food101_pairs.csv")
    kept = [(a, b) for a, b in zip(pairs["id_a"], pairs["id_b"], strict=True) if a not in drop and b not in drop]
    return len(pairs), sum((a in test) != (b in test) for a, b in kept)


def example(foods: dict, photo: Path = PROCESSED / "sample.jpg") -> list[dict]:
    """The published model's three guesses on the sample photo, for the page hero animation. The photo is not published."""
    if not photo.exists():
        write_sample(photo)
    with Image.open(photo) as im:
        top = Recognizer(MODELS / "classifier.onnx").top(im.convert("RGB"), 3)
    return [{"name": foods[c].name, "p": round(float(v), 4)} for c, v in top]


def per_dish(table: pd.DataFrame, mixed: dict, foods: dict) -> list[dict]:
    """One row per dish for the page: how often it is right on test photos, and what it is most often taken for."""
    rows = []
    for cls, recall, photos in table.sort_values("class")[["class", "recall", "photos"]].itertuples(index=False):
        other, n = mixed[cls]
        rows.append({"class_id": cls, "recall": float(recall), "photos": int(photos),
                     "confused_with": foods[other].name if other else None, "confused_photos": n})
    return rows


# ---------- Evaluation numbers ----------

def evaluate(name: str = CHOSEN) -> tuple[dict, pd.DataFrame, list[dict]]:
    """Every number for evaluation.json (from the official test photos), the per-class table, and ten failures."""
    p, y, names = ev.predict(name, "test")
    threshold = json.loads((MODELS / "classifier.json").read_text(encoding="utf-8"))["threshold"]
    sure = ev.coverage(p, y, [threshold]).iloc[0]
    foods = nutrition.load_foods()
    table = ev.per_class(p, y, names).sort_values("recall", ascending=False, kind="stable").reset_index(drop=True)
    table["name"] = [foods[c].name for c in table["class"]]
    compared = json.loads((REPORTS / "food101_compare_val.json").read_text(encoding="utf-8"))
    split = json.loads(fd.SPLIT.read_text(encoding="utf-8"))
    official = fd.official()
    result = {
        "model": LABELS[name], "dishes": len(names), **ev.summary(p, y),
        "train_photos": int((official["split"] == "train").sum()) - len(split["val"]) - len(split["drop"]),
        "threshold": threshold, "sure": float(sure["sure"]), "accuracy_sure": float(sure["accuracy_sure"]),
        "accuracy_unsure": float(sure["accuracy_unsure"]),
        "compared": [{"model": LABELS[k], "top1": compared[k]["top1"], "size_mb": compared[k]["size_mb"],
                      "median_ms": compared[k]["median_ms"]} for k in LABELS],
        "val_photos": compared[name]["photos"],
        "best": table.head(5)[["name", "recall", "photos"]].to_dict("records"),
        "worst": table.tail(10).iloc[::-1][["name", "recall", "photos"]].to_dict("records"),
        "confused": [{"a": foods[r.a].name, "b": foods[r.b].name, "photos": int(r.photos)}
                     for r in ev.confusions(p, y, names, 10).itertuples()],
        "per_class": per_dish(table, ev.mixed_up(p, y, names), foods),
        "example": example(foods),
    }
    return result, table, failures(p, y, ev.photos("test"), names)


def sensitivity(classes=("pizza", "ramen", "hamburger", "caesar_salad", "chocolate_cake")) -> pd.DataFrame:
    """kcal at 0.7, 1, and 1.3 times the usual portion."""
    foods = nutrition.load_foods()
    est = [(foods[c].name, nutrition.estimate(foods[c])) for c in classes]
    return pd.DataFrame([{"dish": n, "portion (g)": round(e["grams"]), "kcal 0.7x": round(e["kcal_low"]),
                          "kcal 1x": round(e["kcal"]), "kcal 1.3x": round(e["kcal_high"])} for n, e in est])


# ---------- Writing evaluation.md: one function per section ----------

def md_table(df: pd.DataFrame) -> str:
    """A Markdown table; floats get three decimals, missing values are written "-"."""
    def cell(v) -> str:
        return "-" if pd.isna(v) else f"{v:.3f}" if isinstance(v, float) else str(v)

    rows = [map(str, df.columns), ["---"] * len(df.columns), *([cell(v) for v in r] for r in df.itertuples(index=False))]
    return "\n".join(f"| {' | '.join(r)} |" for r in rows)


def pct(v: float) -> str:
    """0.9012 -> "90.1%"."""
    return f"{v * 100:.1f}%"


def _recognition(r: dict, found: int, crossing: int) -> list[str]:
    """Recognition section: accuracy on the test photos, the confidence threshold, and leaks."""
    accuracy = {"first guess right": pct(r["top1"]), "95% interval": f"{pct(r['top1_ci'][0])} to {pct(r['top1_ci'][1])}",
                "right in top 3": pct(r["top3"]), "right in top 5": pct(r["top5"])}
    return [
        "## Recognition (official Food-101 test photos)", "",
        (f"Model {r['model']}, {r['photos']:,} test photos, {r['dishes']} dishes (250 photos per dish), "
         "run through ONNX Runtime with the same file as the page."), "",
        md_table(pd.DataFrame([accuracy])), "",
        (f"The confidence threshold {r['threshold']} was chosen on the validation photos: the lowest threshold at which "
         f"\"sure\" guesses are right at least {TARGET:.0%} of the time. On the test photos, {pct(r['sure'])} of photos "
         f"count as sure and {pct(r['accuracy_sure'])} of those are right. On the rest, marked unsure, the first guess "
         f"is right {pct(r['accuracy_unsure'])} of the time."), "",
        (f"Leaks: the audit found {found} duplicate pairs. After cleaning, {crossing} pairs are still split "
         "between train/validation and test."), "",
        ("The test photos were run twice, each time after the model and the confidence threshold were fixed: first for the "
         "16-bit model, then for its 4-bit copy, which the page uses. Nothing was tuned on them."), "",
    ]


def _experiments(r: dict) -> list[str]:
    """Section comparing the models on the validation photos, and the pairs confused most often."""
    models = [{"model": m["model"], "first guess right": pct(m["top1"]), "size (MB)": str(m["size_mb"]),
               "median per photo (ms, laptop CPU)": str(m["median_ms"])} for m in r["compared"]]
    return [
        "## Experiment comparison (validation photos)", "", md_table(pd.DataFrame(models)), "",
        "No plot of AP against training examples: every class has nearly the same number of photos (a balanced dataset).", "",
        "## Pairs confused most often", "",
        md_table(pd.DataFrame(r["confused"])), "",
    ]


def _failures(fails: list[dict], causes: dict) -> list[str]:
    """Section with ten failure examples, with causes from configs/failure_causes.yaml."""
    return [
        "## Ten failure examples", "",
        ("The most confident mistakes, one per dish. Causes were written after looking at each photo "
         "(`configs/failure_causes.yaml`). The photos stay on the local computer because their license is limited."), "",
        *[f"{i}. `{f['id']}`: label {f['truth']}, guessed {f['guess']} (confidence {f['confidence']:.2f}). "
          f"{causes.get(f['id'], 'Not reviewed yet.')}" for i, f in enumerate(fails, 1)], "",
    ]


def _nutrition(foods: pd.DataFrame) -> list[str]:
    """Nutrition mapping section: method per dish, flagged rows, and portion sensitivity."""
    def flag(k: str) -> int:
        return int(foods["flags"].fillna("").str.split(";").map(lambda f: k in f).sum())

    return [
        "## Nutrition mapping", "",
        md_table(foods["method"].value_counts().rename_axis("method").reset_index(name="dishes")), "",
        (f"Flagged by the Atwater test (more than 15 percent apart): {flag('atwater')}. More than 25 percent from CIQUAL: "
         f"{flag('ciqual')} of {int(foods['ciqual_kcal'].notna().sum())} dishes "
         "that have a search hit; the comparison entry is found automatically by name, "
         "so some are not the same dish."), "",
        f"Portion borrowed from a similar entry: {flag('portion_analog')}. No sourced portion: {flag('portion_missing')}.", "",
        "## Portion sensitivity", "", md_table(sensitivity()), "",
    ]


def _per_class(table: pd.DataFrame) -> list[str]:
    """Per-class table section."""
    return [
        "## Per class", "",
        ("`recall`: share of that dish's photos recognized correctly. "
         "`precision`: share of guesses of that dish that are right."), "",
        md_table(table[["class", "recall", "precision", "top3"]]), "",
    ]


def write(name: str = CHOSEN) -> Path:
    """Write evaluation.md, evaluation.json, test_per_class.csv, and the local failure sheet."""
    r, table, fails = evaluate(name)
    draw_failures(fails)
    causes = yaml.safe_load(CAUSES.read_text(encoding="utf-8")) if CAUSES.exists() else {}
    foods = pd.read_csv(nutrition.FOODS_CSV)
    found, crossing = leaks()
    lines = [
        "# Evaluation", "", "Generated by `05_evaluate_and_export.ipynb`. Do not edit by hand.", "", DISCLAIMER, "",
        *_recognition(r, found, crossing), *_experiments(r), *_failures(fails, causes), *_nutrition(foods), *_per_class(table),
    ]
    table.to_csv(REPORTS / "test_per_class.csv", index=False, lineterminator="\n")
    (REPORTS / "evaluation.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (REPORTS / "evaluation.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return REPORTS / "evaluation.md"
