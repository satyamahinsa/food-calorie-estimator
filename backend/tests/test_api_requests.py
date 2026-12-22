"""Edge, negative and security checks of request handling (fake model: these checks are about the HTTP layer)."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
from PIL import Image

from backend.tests.helpers import ROOT, encode, noise, post

MAX = 8 * 1024 * 1024


def is_error(r, status: int, code: str) -> bool:
    """Same error shape the page reads: {"error": {"code", "message"}}."""
    body = r.json()
    return r.status_code == status and body.get("error", {}).get("code") == code and body["error"].get("message")


@pytest.mark.parametrize("kind", ["empty", "gif", "bmp", "tiff", "svg_script", "html_script", "pdf", "text"])
def test_non_jpeg_png_webp_rejected_with_415(fresh_client, kind):
    """Only JPEG/PNG/WebP may reach the model, decided from content (not the .jpg name); script files must never pass."""
    img = Image.new("RGB", (40, 30), "blue")
    data = {
        "empty": b"",
        "gif": encode(img, "GIF"),
        "bmp": encode(img, "BMP"),
        "tiff": encode(img, "TIFF"),
        "svg_script": b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
        "html_script": b"<html><script>alert(document.cookie)</script></html>",
        "pdf": b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF",
        "text": "nasi goreng 🍛".encode(),
    }[kind]
    r = post(fresh_client, data, "photo.jpg")
    assert is_error(r, 415, "not_an_image"), r.text
    assert "<script>" not in r.text


def test_corrupt_png_rejected_with_422(fresh_client):
    """A broken PNG (damaged pixel data) must give a clear 422, not a 500."""
    data = bytearray(encode(noise((200, 200)), "PNG"))
    mid = len(data) // 2
    data[mid:mid + 400] = b"\x00" * 400
    r = post(fresh_client, bytes(data))
    assert is_error(r, 422, "corrupt_image"), r.text


def test_size_limit_boundary(fresh_client):
    """Exactly 8 MB is allowed; one byte more is refused with the documented 413."""
    jpeg = encode(noise((64, 48)), "JPEG")
    at_limit = jpeg + b"\x00" * (MAX - len(jpeg))  # bytes after the JPEG end marker are ignored by decoders
    assert len(at_limit) == MAX
    assert post(fresh_client, at_limit).status_code == 200
    r = post(fresh_client, at_limit + b"\x00")
    assert is_error(r, 413, "too_large"), r.text


def test_wrong_form_field_uses_documented_error_shape(fresh_client):
    """Every error should share the {"error": {code, message}} shape the page relies on, also for a missing field."""
    r = post(fresh_client, encode(noise(), "JPEG"), field="file")
    assert 400 <= r.status_code < 500
    assert "error" in r.json(), f"status {r.status_code}, body {r.text[:200]}"


def test_upload_without_content_length_refused(fresh_client):
    """Without a declared size the server must refuse (411) instead of reading an unbounded body."""
    boundary = "qaboundary"
    parts = [f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"p.jpg\"\r\n"
             "Content-Type: image/jpeg\r\n\r\n".encode(), encode(noise(), "JPEG"), f"\r\n--{boundary}--\r\n".encode()]
    r = fresh_client.post("/api/analyze", content=iter(parts),
                          headers={"content-type": f"multipart/form-data; boundary={boundary}"})
    assert is_error(r, 411, "length_required"), r.text


def test_oversized_body_refused_before_decoding(fresh_client):
    """A 9 MB upload is refused by size alone (413), so huge bodies never reach the decoder."""
    r = post(fresh_client, b"\xff\xd8" + b"\x00" * (9 * 1024 * 1024))
    assert is_error(r, 413, "too_large"), r.text


def test_rate_limit_blocks_then_recovers_after_a_minute(fresh_client, monkeypatch):
    """The limit must stop floods but let the visitor back in after the 60 s window."""
    from backend.app import main, settings

    clock = [1000.0]
    monkeypatch.setattr(main.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(settings, "RATE_LIMIT", 3)
    fresh_client.app.state.hits.clear()
    photo = encode(noise((64, 48)), "JPEG")
    assert [post(fresh_client, photo).status_code for _ in range(3)] == [200, 200, 200]
    assert is_error(post(fresh_client, photo), 429, "rate_limited")
    clock[0] += 61
    assert post(fresh_client, photo).status_code == 200


@pytest.mark.parametrize("origin,allowed", [
    ("https://satyamahinsa.my.id", True), ("https://www.satyamahinsa.my.id", True), ("http://localhost:3000", True),
    ("http://satyamahinsa.my.id", False), ("https://satyamahinsa.my.id.evil.com", False),
    ("https://evil-satyamahinsa.my.id", False), ("null", False),
])
def test_cors_allows_only_the_site_and_local_dev(fresh_client, origin, allowed):
    """Only the portfolio domains (https) and local dev may call the API from a browser."""
    r = fresh_client.options("/api/analyze", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
    got = r.headers.get("access-control-allow-origin")
    assert (got == origin) is allowed and got != "*"


def test_origin_list_from_environment_ignores_spaces():
    """FOOD_ORIGINS written as 'a, b' must still allow b (deployment configuration)."""
    code = "import json; from backend.app import settings; print(json.dumps(settings.ALLOWED_ORIGINS))"
    env = {**os.environ, "FOOD_ORIGINS": " https://a.example , https://b.example,,"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == ["https://a.example", "https://b.example"]


def test_hostile_file_name_is_neither_stored_nor_echoed(fresh_client):
    """A path-traversal or unicode file name must not create files or appear in the response."""
    name = "../../qa_evil_🍕 <script>.jpg"
    # where a traversal name would land relative to the working folder, plus the temp folder
    places = [ROOT, ROOT.parent, ROOT.parent.parent, ROOT / "backend", Path(tempfile.gettempdir())]
    r = post(fresh_client, encode(noise(), "JPEG"), name)
    assert r.status_code == 200
    assert "qa_evil" not in r.text and "<script>" not in r.text
    assert not [p for d in places for p in d.glob("qa_evil*")]


def test_extreme_aspect_ratio_photo_is_handled(real_client):
    """A 8000x2 strip is a valid tiny PNG; it must give a dish quickly instead of exhausting memory."""
    data = encode(Image.new("RGB", (8000, 2), "orange"), "PNG")
    t = time.perf_counter()
    r = post(real_client, data)
    assert r.status_code == 200, r.text
    assert time.perf_counter() - t < 5


def test_exif_location_never_reaches_the_model():
    """Photos often carry GPS; the decoded image passed on must have no EXIF at all."""
    from backend.app.images import read_image

    img = noise((300, 200))
    exif = Image.Exif()
    exif[0x8825] = {1: "N", 2: (6.0, 10.0, 0.0)}  # GPS block
    exif[0x0112] = 6  # rotated 90 degrees
    out, size = read_image(encode(img, "JPEG", exif=exif))
    assert size == (200, 300)
    assert not out.getexif() and "exif" not in out.info
