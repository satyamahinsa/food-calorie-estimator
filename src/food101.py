"""Food-101: read the zip, find duplicate photos, and fix the data split.

Photos are read straight from the zip and never extracted. The official test photos are not changed.
"""

from __future__ import annotations

import functools
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.paths import FOOD101_SPLIT, PROCESSED, RAW

ZIP = RAW / "food101" / "food41.zip"
HASHES = PROCESSED / "food101_hashes.npz"
SPLIT = FOOD101_SPLIT
SIDE = 16  # side of the small image used to re-check similar pairs
MAX_BITS = 6  # most dHash bits that may differ for a pair to be re-checked
CHUNK = 250  # rows compared per step: 250 x 101,000 hashes is about 190 MB at once
MIN_CORR = 0.95  # small-image correlation to count as the same photo; 0.953 was still a true duplicate when checked
VAL_PER_CLASS = 75
SEED = 0


@functools.cache
def _official_rows() -> tuple[tuple[str, str, str], ...]:
    """Contents of meta/train.txt and meta/test.txt; read once per process because the zip is 5.4 GB (about 1.5 s a read)."""
    with zipfile.ZipFile(ZIP) as z:
        return tuple((i, i.split("/")[0], s) for s in ("train", "test") for i in z.read(f"meta/meta/{s}.txt").decode().split())


def official() -> pd.DataFrame:
    """Photos with their class and official split (train/test). A new DataFrame on every call, safe for callers to change."""
    return pd.DataFrame(_official_rows(), columns=["id", "cls", "split"])


def read(z: zipfile.ZipFile, photo: str) -> Image.Image:
    """One photo from the Food-101 zip (`photo` = "class/number") as an RGB image."""
    return Image.open(io.BytesIO(z.read(f"images/{photo}.jpg"))).convert("RGB")


def fingerprint(im: Image.Image) -> tuple[int, np.ndarray]:
    """64-bit dHash and a small normalized greyscale image."""
    grey = im.convert("L")
    a = np.asarray(grey.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = np.packbits((a[:, 1:] > a[:, :-1]).ravel())
    small = np.asarray(grey.resize((SIDE, SIDE), Image.Resampling.BILINEAR), dtype=np.float32).ravel()
    small = small - small.mean()
    return int.from_bytes(bits.tobytes(), "big"), small / (np.linalg.norm(small) + 1e-6)


def _batch(ids: list[str]) -> list[tuple[int, np.ndarray]]:
    """Fingerprints of a batch of photos; runs in a worker process, so it opens the zip itself."""
    with zipfile.ZipFile(ZIP) as z:
        return [fingerprint(read(z, i)) for i in ids]


def hash_all(ids: list[str], workers: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """dHash and small image for every id, in parallel; saved to HASHES and reused when the list is the same."""
    if HASHES.exists():
        d = np.load(HASHES, allow_pickle=False)
        if list(d["ids"]) == ids:
            return d["h"], d["small"]
    chunks = [ids[i : i + 500] for i in range(0, len(ids), 500)]
    with ProcessPoolExecutor(workers) as ex:
        out = [x for part in ex.map(_batch, chunks) for x in part]
    h = np.array([x[0] for x in out], dtype=np.uint64)
    small = np.stack([x[1] for x in out]).astype(np.float32)
    HASHES.parent.mkdir(parents=True, exist_ok=True)
    np.savez(HASHES, ids=np.array(ids), h=h, small=small)
    return h, small


def similar_pairs(h: np.ndarray, small: np.ndarray, max_bits: int = MAX_BITS, min_corr: float = MIN_CORR) -> pd.DataFrame:
    """Pairs (a, b) with close dHashes and nearly equal small images."""
    found = []
    for s in range(0, len(h), CHUNK):
        bits = np.bitwise_count(h[s : s + CHUNK, None] ^ h[None, s:])
        a, b = np.nonzero(bits <= max_bits)
        keep = b > a
        a, b = a[keep] + s, b[keep] + s
        corr = np.einsum("ij,ij->i", small[a], small[b])
        ok = corr >= min_corr
        found.append(np.column_stack([a[ok], b[ok], corr[ok]]))
    f = np.concatenate(found)
    return pd.DataFrame({"a": f[:, 0].astype(int), "b": f[:, 1].astype(int), "corr": f[:, 2].round(4)})


def groups(n: int, pairs: pd.DataFrame) -> np.ndarray:
    """A group number per photo; photos linked through pairs get the same group."""
    root = list(range(n))

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for a, b in zip(pairs["a"], pairs["b"], strict=True):
        ra, rb = find(a), find(b)
        root[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


def assign(df: pd.DataFrame, val_per_class: int = VAL_PER_CLASS, seed: int = SEED) -> pd.DataFrame:
    """Add a `use` column: train, val, test, or drop. Needs the columns id, cls, split, group.

    Dropped from training: duplicates of test photos, groups labeled with more than one class, and second and later copies.
    """
    df = df.copy()
    df["use"], df["why"] = df["split"], ""
    train = df["split"] == "train"
    in_test = df["group"].isin(df.loc[~train, "group"])
    mixed = df.groupby("group")["cls"].transform("nunique") > 1
    again = df[train].duplicated("group").reindex(df.index, fill_value=False)
    for mask, why in ((again, "copy"), (mixed, "mixed labels"), (in_test, "test duplicate")):
        df.loc[train & mask, ["use", "why"]] = ["drop", why]
    left = df[df["use"] == "train"]
    val = left.groupby("cls", group_keys=False).sample(val_per_class, random_state=seed)
    df.loc[val.index, "use"] = "val"
    return df


def save_split(df: pd.DataFrame, path: Path = SPLIT) -> None:
    """Only the validation and dropped lists; everything else follows the official split."""
    out = {k: sorted(df.loc[df["use"] == k, "id"]) for k in ("val", "drop")}
    path.write_text(json.dumps({"seed": SEED, **out}, indent=0), encoding="utf-8", newline="\n")


def photo_sheet(cells: list[tuple[str, str]], path: Path, cols: int, side: int, caption: int = 14, quality: int = 80) -> Path:
    """Review sheet: Food-101 photos (id, caption) in `cols` columns, the caption above each photo."""
    rows = -(-len(cells) // cols)
    sheet = Image.new("RGB", (cols * side, rows * (side + caption)), "white")
    draw = ImageDraw.Draw(sheet)
    with zipfile.ZipFile(ZIP) as z:
        for k, (photo, text) in enumerate(cells):
            im = read(z, photo)
            im.thumbnail((side - 6, side - 6))
            x, y = k % cols * side, k // cols * (side + caption)
            sheet.paste(im, (x, y + caption))
            draw.text((x + 2, y + 2), text, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=quality)
    return path


def contact_sheet(df: pd.DataFrame, path: Path, n: int = 60, seed: int = SEED, cols: int = 6, side: int = 150) -> Path:
    """A sheet of n random training photos with their labels, for review by eye."""
    pick = df[df["split"] == "train"].sample(n, random_state=seed)
    return photo_sheet([(r.id, f"{k} {r.cls}") for k, r in enumerate(pick.itertuples())], path, cols, side)


def pair_sheet(df: pd.DataFrame, pairs: pd.DataFrame, path: Path, side: int = 180) -> Path:
    """Duplicate pairs side by side (one pair per row) with their correlation."""
    ids = df["id"].to_numpy()
    cells = [cell for r in pairs.itertuples()
             for cell in ((ids[r.a], f"{ids[r.a]} | correlation {r.corr}"), (ids[r.b], ids[r.b]))]
    return photo_sheet(cells, path, cols=2, side=side, caption=16)
