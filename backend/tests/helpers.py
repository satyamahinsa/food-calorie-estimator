"""Small helpers shared by the API tests."""

import io
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def encode(img: Image.Image, fmt: str = "JPEG", **kw) -> bytes:
    """Image -> bytes in the given format."""
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


def noise(size=(640, 480), mode="RGB", seed=0) -> Image.Image:
    """A random-looking photo, so compression does not make it trivially small."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(a, "RGB").convert(mode)


def post(client, data: bytes, name: str = "photo.jpg", field: str = "image", mime: str = "image/jpeg"):
    """Upload bytes the way the page does (multipart, one file)."""
    return client.post("/api/analyze", files={field: (name, data, mime)})
