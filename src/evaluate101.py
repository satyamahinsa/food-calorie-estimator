"""Evaluate the Food-101 classifier through ONNX, with the same files the page can use.

Probabilities are cached in data/processed/ so analyses can be repeated without running the model again.
"""

from __future__ import annotations

import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import food101 as fd
from src.paths import MODELS, PROCESSED, REPORTS
from src.recognize import Recognizer

RUNS = MODELS / "food101"
WORKERS = 6  # photos handled at the same time; they share one copy of the model
THRESHOLDS = tuple(round(0.2 + 0.05 * i, 2) for i in range(15))  # confidence thresholds tried: 0.20 to 0.90


def photos(split: str) -> list[str]:
    """Validation photos (held out from the official training data) or the official test photos."""
    if split == "val":
        return json.loads(fd.SPLIT.read_text(encoding="utf-8"))["val"]
    if split == "test":
        d = fd.official()
        return list(d.loc[d["split"] == "test", "id"])
    raise ValueError(split)


def predict(name: str, split: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(probabilities, true labels, class names) for one model and one split."""
    names = json.loads((RUNS / f"{name}.json").read_text(encoding="utf-8"))["names"]
    index = {c: i for i, c in enumerate(names)}
    ids = photos(split)
    y = np.array([index[i.split("/")[0]] for i in ids])
    cache = PROCESSED / f"probs_{name}_{split}.npz"
    if cache.exists():
        d = np.load(cache)
        if list(d["ids"]) == ids:
            return d["p"], y, names
    model = Recognizer(RUNS / f"{name}.onnx", threads=1)  # only loaded when the probabilities must be recomputed
    with zipfile.ZipFile(fd.ZIP) as z, ThreadPoolExecutor(WORKERS) as pool:
        p = np.stack(list(pool.map(lambda i: model.probs(fd.read(z, i)), ids))).astype(np.float32)
    np.savez(cache, ids=np.array(ids), p=p)
    return p, y, names


def topk(p: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """Right/wrong per photo: whether the true class is among the top k guesses."""
    return (np.argsort(-p, 1)[:, :k] == y[:, None]).any(1)


def _resample_means(values: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Means of `values` over n resamples (with replacement) of the same size."""
    rng = np.random.default_rng(seed)
    return np.array([values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)])


def bootstrap(values: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 percent interval of the mean of `values`, by resampling photos."""
    return tuple(np.percentile(_resample_means(values, n, seed), [2.5, 97.5]).round(4).tolist())


def per_class(p: np.ndarray, y: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Per dish: number of photos, recall, precision, and share of photos right within the top three guesses."""
    pred = p.argmax(1)
    rows = []
    for c, name in enumerate(names):
        mine, called = y == c, pred == c
        tp = (mine & called).sum()
        rows.append({"class": name, "photos": int(mine.sum()), "recall": tp / max(mine.sum(), 1),
                     "precision": tp / max(called.sum(), 1), "top3": topk(p[mine], y[mine], 3).mean()})
    return pd.DataFrame(rows).round(4)


def confusions(p: np.ndarray, y: np.ndarray, names: list[str], n: int = 12) -> pd.DataFrame:
    """Class pairs confused most often, both directions added up."""
    pred = p.argmax(1)
    wrong = pd.DataFrame({"a": np.minimum(pred, y), "b": np.maximum(pred, y)})[pred != y]
    out = wrong.value_counts().head(n).rename("photos").reset_index()
    return out.assign(a=[names[i] for i in out["a"]], b=[names[i] for i in out["b"]])


def mixed_up(p: np.ndarray, y: np.ndarray, names: list[str]) -> dict[str, tuple[str | None, int]]:
    """Per class: the most common wrong guess for its own photos, and how many photos. Ties: lowest class index."""
    pred = p.argmax(1)
    out = {}
    for c, name in enumerate(names):
        wrong = pred[(y == c) & (pred != c)]
        if not len(wrong):
            out[name] = (None, 0)
            continue
        counts = np.bincount(wrong, minlength=len(names))
        out[name] = (names[int(counts.argmax())], int(counts.max()))
    return out


def coverage(p: np.ndarray, y: np.ndarray, thresholds=THRESHOLDS) -> pd.DataFrame:
    """For each threshold: how many photos count as sure, and what share of those is right."""
    best, ok = p.max(1), p.argmax(1) == y
    return pd.DataFrame([{"threshold": round(float(t), 2), "sure": (best >= t).mean(), "accuracy_sure": ok[best >= t].mean(),
                          "accuracy_unsure": ok[best < t].mean()} for t in thresholds]).round(4)


def latency(name: str, n: int = 50) -> dict:
    """Time per photo on this CPU: preprocessing + model, median and 95th percentile."""
    model = Recognizer(RUNS / f"{name}.onnx")
    ids = photos("val")
    with zipfile.ZipFile(fd.ZIP) as z:
        imgs = [fd.read(z, i) for i in ids[:: max(1, len(ids) // n)][:n]]
    for im in imgs[:3]:  # warm-up: the first ONNX Runtime calls are slower
        model.probs(im)
    ms = []
    for im in imgs:
        t = time.perf_counter()
        model.probs(im)
        ms.append((time.perf_counter() - t) * 1000)
    return {"median_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1)}


def summary(p: np.ndarray, y: np.ndarray) -> dict:
    """Accuracy of the first guess (with a 95 percent interval), the top three, and the top five."""
    one = topk(p, y, 1)
    return {"photos": len(y), "top1": round(one.mean(), 4), "top1_ci": bootstrap(one),
            "top3": round(topk(p, y, 3).mean(), 4), "top5": round(topk(p, y, 5).mean(), 4)}


def size_mb(path: Path) -> float:
    """File size in MB (10^6 bytes), one decimal."""
    return round(path.stat().st_size / 1e6, 1)


def paired(pa: np.ndarray, pb: np.ndarray, y: np.ndarray, n: int = 5000, seed: int = 0) -> dict:
    """Difference in first-guess accuracy (b - a) on the same photos, with a paired bootstrap."""
    d = topk(pb, y, 1).astype(float) - topk(pa, y, 1)
    means = _resample_means(d, n, seed)
    return {"diff": round(float(d.mean()), 4), "ci": np.percentile(means, [2.5, 97.5]).round(4).tolist(),
            "share_better": round(float((means > 0).mean()), 4)}


def compare(a: str = "a_effnet_b0", b: str = "b_convnext_tiny", small: str = "b_convnext_tiny_4bit",
            out: Path = REPORTS / "food101_compare_val.json") -> dict:
    """Compare the two experiments and the compressed model on the validation photos; the test photos are not opened here."""
    res, probs = {}, {}
    for name in (a, b, small):
        p, y, _ = predict(name, "val")
        probs[name] = p
        res[name] = {**summary(p, y), "size_mb": size_mb(RUNS / f"{name}.onnx"), **latency(name)}
    res["paired"] = paired(probs[a], probs[b], y)
    res["paired_4bit"] = paired(probs[b], probs[small], y)  # what the compression costs
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
    return res


if __name__ == "__main__":
    print(json.dumps(compare(), indent=1, default=float))
