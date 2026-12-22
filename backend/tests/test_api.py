"""API tests: the result for one photo, rejecting bad files, privacy (nothing written or logged), CORS, and the rate limit."""

import builtins
import io
import os
import tempfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import main, settings
from backend.app.images import read_image


def photo(size=(800, 600), fmt="JPEG", noise=False, **kw) -> bytes:
    img = Image.new("RGB", size, (180, 120, 60))
    if noise:
        img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), np.uint8))
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "RECOGNIZER", "fake")
    with TestClient(main.app) as c:
        yield c


def send(client, data, name="x.jpg", mime="image/jpeg"):
    return client.post("/api/analyze", files={"image": (name, data, mime)})


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_sample_photo(client, fmt):
    r = send(client, photo(fmt=fmt))
    assert r.status_code == 200
    body = r.json()
    assert body["image"] == {"width": 800, "height": 600}
    [item] = body["items"]
    assert item["class_id"] == "pizza" and item["name"] == "Pizza" and not item["uncertain"]
    est = item["estimate"]
    assert est["kcal_low"] < est["kcal"] < est["kcal_high"] and body["total"]["kcal"] == est["kcal"]
    assert body["versions"]["mode"] == "fake"


def test_unsure_photo_keeps_three_guesses(client):
    """Below the threshold: still sent, marked unsure, with the top three guesses."""
    [item] = send(client, photo((600, 800))).json()["items"]
    assert item["uncertain"] and [a["class_id"] for a in item["alternatives"]] == ["steak", "filet_mignon", "takoyaki"]


def test_rejects_non_image(client):
    r = send(client, b"#!/bin/sh\necho hello\n", "photo.jpg")
    assert r.status_code == 415 and r.json()["error"]["code"] == "not_an_image"


def test_rejects_unsupported_format(client):
    assert send(client, photo(fmt="GIF"), "x.gif", "image/gif").status_code == 415


def test_rejects_truncated_image(client):
    assert send(client, photo(noise=True)[:20_000]).status_code == 422


def test_rejects_huge_file(client):
    assert send(client, b"\xff\xd8\xff" + b"0" * (settings.MAX_BYTES + 100_000)).status_code == 413


def test_rejects_too_many_pixels(client):
    data = photo((9000, 5000), "PNG")  # small as a file, large in pixels
    assert len(data) < settings.MAX_BYTES
    assert send(client, data).status_code == 413


def test_exif_rotation_and_location_removed():
    exif = Image.Exif()
    exif[0x0112] = 6
    exif.get_ifd(0x8825)[2] = (7.0, 15.0, 0.0)
    img, size = read_image(photo((400, 200), exif=exif))
    assert size == (200, 400) and img.size == (200, 400)
    assert not img.getexif() and "exif" not in img.info


def test_large_image_keeps_original_size(client):
    assert send(client, photo((4000, 3000))).json()["image"] == {"width": 4000, "height": 3000}


def test_nothing_written_to_disk(client, monkeypatch):
    """A 3 MB photo (above the default 1 MB spool limit) must not touch the disk."""
    data = photo((1400, 1100), noise=True, quality=98)
    assert len(data) > 1_500_000
    touched = []
    real_open, real_os_open = builtins.open, os.open

    def spy_open(file, mode="r", *a, **k):
        if set(mode) & set("wax+"):
            touched.append(str(file))
        return real_open(file, mode, *a, **k)

    def spy_os_open(path, flags, *a, **k):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            touched.append(str(path))
        return real_os_open(path, flags, *a, **k)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(os, "open", spy_os_open)
    monkeypatch.setattr(tempfile, "TemporaryFile", lambda *a, **k: touched.append("TemporaryFile"))
    assert send(client, data).status_code == 200
    assert touched == []


def test_photo_name_not_logged(client, caplog):
    caplog.set_level("DEBUG")
    send(client, photo(), "family-secret.jpg")
    assert "family-secret" not in caplog.text


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT", 2)
    codes = [send(client, photo()).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_cors_only_known_origins(client):
    ok = client.get("/api/health", headers={"Origin": "https://satyamahinsa.my.id"})
    bad = client.get("/api/health", headers={"Origin": "https://another-site.example"})
    assert ok.headers["access-control-allow-origin"] == "https://satyamahinsa.my.id"
    assert "access-control-allow-origin" not in bad.headers


def test_error_responses_carry_cors(client, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT", 0)
    r = client.post("/api/analyze", files={"image": ("x.jpg", photo(), "image/jpeg")},
                    headers={"Origin": "https://satyamahinsa.my.id"})
    assert r.status_code == 429 and "access-control-allow-origin" in r.headers


def test_foods_and_health(client):
    body = client.get("/api/foods").json()
    foods = {f["class_id"]: f for f in body["foods"]}
    assert body["range"] == [0.7, 1.3] and len(foods) == 101
    for f in foods.values():  # every dish traces to a named entry with a link
        assert f["nutrition"]["entry"] and f["nutrition"]["source"] and f["nutrition"]["links"], f["class_id"]
        assert all(u.startswith("https://") for u in f["nutrition"]["links"])
    assert foods["takoyaki"]["portion_g"] is None
    borrowed = {c for c, f in foods.items() if f["portion_from"]}
    assert borrowed == {"beef_carpaccio", "croque_madame", "foie_gras", "macarons", "panna_cotta"}
    assert all(foods[c]["portion_from"]["link"].startswith("https://") for c in borrowed)
    assert client.get("/api/health").json()["versions"]["nutrition"].startswith("USDA")


def test_missing_model_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "RECOGNIZER", "onnx")
    monkeypatch.setattr(settings, "MODEL_PATH", tmp_path / "missing.onnx")
    with pytest.raises(FileNotFoundError), TestClient(main.app):
        pass


def test_missing_image_field_uses_error_shape(client):
    r = client.post("/api/analyze", files={"file": ("x.jpg", photo(), "image/jpeg")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "missing_image"
