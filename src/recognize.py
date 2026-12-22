"""ONNX classifier inference on the CPU: one photo -> the top three guesses.

Used by the backend and the evaluation, so the evaluation numbers come from the same code that serves
users. Needs only numpy, Pillow, and onnxruntime.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

# Longest side kept at most this many times the shortest. The center crop only uses the middle of the photo, so a
# strip such as 8000x2 is trimmed first instead of being enlarged to 1,024,000x256 pixels (hundreds of MB).
# The widest Food-101 photo is 4.2:1, so no dataset photo is affected and the evaluation numbers stay the same.
MAX_RATIO = 5


def preprocess(img: Image.Image, resize: int, size: int, mean, std) -> np.ndarray:
    """Same as the validation transform in classify.py: short side to `resize`, center crop `size`, normalize."""
    w, h = img.size
    keep = MAX_RATIO * min(w, h)
    if max(w, h) > keep:  # trim the long side around the center; the crop below lies well inside what is kept
        left, top = (w - keep) // 2 if w > h else 0, (h - keep) // 2 if h > w else 0
        img = img.crop((left, top, left + min(w, keep), top + min(h, keep)))
        w, h = img.size
    if w <= h:
        nw, nh = resize, int(resize * h / w)
    else:
        nw, nh = int(resize * w / h), resize
    img = img.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR)
    left, top = round((nw - size) / 2), round((nh - size) / 2)
    a = np.asarray(img.crop((left, top, left + size, top + size)), np.float32) / 255
    return ((a - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)).transpose(2, 0, 1)[None]


class Recognizer:
    """Weights + metadata (class names, size, version, threshold) from <model>.{onnx,json}."""

    kind = "onnx"

    def __init__(self, model: str | Path, threads: int = 0):
        import onnxruntime as ort

        self.meta = json.loads(Path(model).with_suffix(".json").read_text(encoding="utf-8"))
        self.names, self.version = self.meta["names"], self.meta["version"]
        self.threshold = self.meta.get("threshold")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])

    def probs(self, img: Image.Image) -> np.ndarray:
        """Probabilities of every class for one photo, in the order of `names`."""
        m = self.meta
        return self.session.run(None, {"image": preprocess(img, m["resize"], m["size"], m["mean"], m["std"])})[0][0]

    def top(self, img: Image.Image, k: int = 3) -> list[tuple[str, float]]:
        """The top k guesses as (class name, probability), most confident first."""
        p = self.probs(img)
        return [(self.names[i], float(p[i])) for i in np.argsort(-p)[:k]]


class FakeRecognizer:
    """FAKE results for API tests: a wide photo gets a sure answer, a tall photo an unsure one."""

    kind, version, threshold = "fake", "fake", 0.55

    def top(self, img: Image.Image, k: int = 3) -> list[tuple[str, float]]:
        """A fixed answer that depends only on the photo's orientation."""
        sure = img.width >= img.height
        if sure:
            return [("pizza", 0.91), ("garlic_bread", 0.03), ("bruschetta", 0.02)][:k]
        return [("steak", 0.41), ("filet_mignon", 0.38), ("takoyaki", 0.06)][:k]
