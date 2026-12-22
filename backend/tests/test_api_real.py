"""Smoke, integration and end-to-end checks of the API with the real ONNX model (no fake recognizer)."""

import csv
import json

import pytest
from PIL import Image

from backend.tests.helpers import ROOT, encode, noise, post

CSV = ROOT / "data" / "nutrition" / "food101.csv"
META = json.loads((ROOT / "models" / "classifier.json").read_text(encoding="utf-8"))


def rows() -> dict[str, dict]:
    with open(CSV, encoding="utf-8", newline="") as f:
        return {r["class"]: r for r in csv.DictReader(f)}


def test_smoke_health_with_real_model(real_client):
    """The server must start with the real model and say so (not the fake one)."""
    r = real_client.get("/api/health")
    assert r.status_code == 200
    v = r.json()["versions"]
    assert r.json()["status"] == "ok" and v["mode"] == "onnx" and v["model"] == "b_convnext_tiny"


def test_sample_pizza_recognized_with_traceable_estimate(real_client, sample_bytes):
    """Main journey: a pizza photo gives pizza, sure, three sorted guesses, and kcal computed from the named table row."""
    r = post(real_client, sample_bytes)
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["items"]) == 1
    item = body["items"][0]
    assert item["class_id"] == "pizza"
    assert item["confidence"] >= META["threshold"] and item["uncertain"] is False
    conf = [a["confidence"] for a in item["alternatives"]]
    assert len(conf) == 3 and conf == sorted(conf, reverse=True) and item["alternatives"][0]["class_id"] == "pizza"
    row = rows()["pizza"]
    grams = float(row["portion_g"])
    kcal = float(row["kcal_per_100g"]) * grams / 100
    est = item["estimate"]
    assert est["grams"] == pytest.approx(grams, abs=0.05)
    assert est["kcal"] == pytest.approx(kcal, abs=0.06)
    assert est["kcal_low"] == pytest.approx(kcal * 0.7, abs=0.06)
    assert est["kcal_high"] == pytest.approx(kcal * 1.3, abs=0.06)
    for k, col in (("protein_g", "protein_g"), ("fat_g", "fat_g"), ("carb_g", "carb_g")):
        assert est[k] == pytest.approx(float(row[col]) * grams / 100, abs=0.06)
    assert body["total"] == {k: est[k] for k in body["total"]}


def test_reports_original_image_size_and_no_image_data(real_client, sample_bytes):
    """The response reports the original size and never echoes the photo back."""
    import io

    w, h = Image.open(io.BytesIO(sample_bytes)).size
    r = post(real_client, sample_bytes)
    assert r.json()["image"] == {"width": w, "height": h}
    assert len(r.content) < 3000 and "base64" not in r.text and "data:image" not in r.text
    assert set(r.json()) == {"image", "items", "total", "versions"}


def test_foods_table_covers_every_model_class(real_client):
    """The page recalculates from /api/foods, so every class the model can return must be there, with sources."""
    body = real_client.get("/api/foods").json()
    foods = {f["class_id"]: f for f in body["foods"]}
    assert body["range"] == [0.7, 1.3]
    assert len(foods) == 101 and set(foods) == set(META["names"])
    for f in foods.values():
        assert f["nutrition"]["links"] and all(u.startswith("https://") for u in f["nutrition"]["links"]), f["class_id"]
        assert f["portion_g"] is None or f["portion_g"] > 0, f["class_id"]
        assert all(v >= 0 for v in f["per_100g"].values()), f["class_id"]
    assert foods["takoyaki"]["portion_g"] is None  # no written source: not guessed


def test_versions_identical_on_every_endpoint(real_client, sample_bytes):
    """Model, dataset and table versions must be the same everywhere, so results can be traced."""
    a = real_client.get("/api/health").json()["versions"]
    b = real_client.get("/api/foods").json()["versions"]
    c = post(real_client, sample_bytes).json()["versions"]
    assert a == b == c


def test_no_portion_dish_gives_null_estimate_and_zero_total(real_client, monkeypatch, sample_bytes):
    """A dish without a sourced portion must come back with estimate None and not break the total."""
    state = real_client.app.state
    monkeypatch.setattr(state.model, "top", lambda img, k=3: [("takoyaki", 0.9), ("gyoza", 0.05), ("dumplings", 0.02)])
    r = post(real_client, sample_bytes)
    assert r.status_code == 200
    assert r.json()["items"][0]["estimate"] is None
    assert all(v == 0 for v in r.json()["total"].values())


@pytest.mark.parametrize("kind", ["rgba_png", "palette_png", "grey_jpeg", "la_png", "cmyk_jpeg", "i16_png", "webp",
                                  "progressive_jpeg", "tiny_1x1", "lossless_webp_alpha"])
def test_unusual_but_valid_images_are_accepted(real_client, kind):
    """Phones and editors save many image modes; each valid JPEG/PNG/WebP must get a dish, not a 500."""
    base = noise((320, 240))
    data = {
        "rgba_png": lambda: encode(base.convert("RGBA"), "PNG"),
        "palette_png": lambda: encode(base.convert("P"), "PNG", transparency=0),
        "grey_jpeg": lambda: encode(base.convert("L"), "JPEG"),
        "la_png": lambda: encode(base.convert("LA"), "PNG"),
        "cmyk_jpeg": lambda: encode(base.convert("CMYK"), "JPEG"),
        "i16_png": lambda: encode(base.convert("L").convert("I;16"), "PNG"),
        "webp": lambda: encode(base, "WEBP"),
        "progressive_jpeg": lambda: encode(base, "JPEG", progressive=True),
        "tiny_1x1": lambda: encode(Image.new("RGB", (1, 1), "red"), "PNG"),
        "lossless_webp_alpha": lambda: encode(base.convert("RGBA"), "WEBP", lossless=True),
    }[kind]()
    r = post(real_client, data)
    assert r.status_code == 200, r.text
    assert r.json()["items"][0]["class_id"] in META["names"]
