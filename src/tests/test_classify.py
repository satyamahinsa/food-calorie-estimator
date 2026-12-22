"""Small tests of the Food-101 split and classifier training, on a fake zip."""

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import classify as cl
from src import food101 as fd

CLASSES = ["apple_pie", "pizza", "ramen"]
SPLIT = {"val": ["pizza/0", "ramen/0", "apple_pie/0"], "drop": []}


def small(name: str, **kw) -> cl.Config:
    """A tiny config (32 px, no pretrained weights, no loader workers) so tests run fast on the CPU."""
    base = {"size": 32, "epochs": 3, "patience": 9, "batch": 4, "workers": 0, "pretrained": False}
    return cl.Config(name, "efficientnet_b0", **{**base, **kw})


def photo(seed: int) -> Image.Image:
    """A small fake photo that differs for every seed."""
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (4, 4, 3), np.uint8)).resize((48, 40), Image.Resampling.BICUBIC)


@pytest.fixture
def food_zip(tmp_path):
    """A zip laid out like Food-101 with 3 classes: 8 training and 2 test photos per class."""
    path = tmp_path / "food.zip"
    train = [f"{c}/{i}" for c in CLASSES for i in range(8)]
    test = [f"{c}/{100 + i}" for c in CLASSES for i in range(2)]
    with zipfile.ZipFile(path, "w") as z:
        for k, p in enumerate(train + test):
            buf = io.BytesIO()
            photo(k).save(buf, "JPEG")
            z.writestr(f"images/{p}.jpg", buf.getvalue())
        z.writestr("meta/meta/classes.txt", "\n".join(CLASSES))
        z.writestr("meta/meta/train.txt", "\n".join(train))
        z.writestr("meta/meta/test.txt", "\n".join(test))
    return path


def test_assign_drops_leaks_and_copies():
    df = pd.DataFrame({
        "id": ["a/1", "a/2", "a/3", "b/1", "b/2", "a/9", "b/9"],
        "cls": ["a", "a", "a", "b", "b", "a", "b"],
        "split": ["train"] * 5 + ["test"] * 2,
        "group": [0, 0, 5, 3, 6, 5, 7],  # a/1 = a/2 (copy), a/3 = a/9 (leaks into test)
    })
    out = fd.assign(df, val_per_class=1).set_index("id")
    assert out.loc["a/2", "why"] == "copy" and out.loc["a/3", "why"] == "test duplicate"
    assert out.loc["a/1", "use"] in ("train", "val") and (out.loc[["a/9", "b/9"], "use"] == "test").all()
    assert (out["use"] == "val").sum() == 2


def test_assign_drops_mixed_labels():
    df = pd.DataFrame({"id": ["a/1", "b/1", "a/2", "b/2"], "cls": ["a", "b", "a", "b"],
                       "split": ["train"] * 4, "group": [0, 0, 2, 3]})
    out = fd.assign(df, val_per_class=0).set_index("id")
    assert (out.loc[["a/1", "b/1"], "why"] == "mixed labels").all()


def test_similar_pairs_finds_edited_copy():
    rng = np.random.default_rng(0)
    base = Image.fromarray(rng.integers(0, 255, (8, 8, 3), np.uint8)).resize((128, 128), Image.Resampling.BICUBIC)
    other = Image.fromarray(rng.integers(0, 255, (8, 8, 3), np.uint8)).resize((128, 128), Image.Resampling.BICUBIC)
    brighter = base.point(lambda v: min(255, int(v * 1.1)))
    prints = [fd.fingerprint(im) for im in (base, brighter, other)]
    pairs = fd.similar_pairs(np.array([p[0] for p in prints], np.uint64), np.stack([p[1] for p in prints]))
    assert pairs[["a", "b"]].values.tolist() == [[0, 1]]


def test_splits_respect_drop_and_val(food_zip):
    src = cl.Source(food_zip)
    split = {"val": ["pizza/0", "ramen/0"], "drop": ["apple_pie/1"]}
    classes, rows = cl.splits(src, split, cl.Config("t", "efficientnet_b0"))
    assert classes == CLASSES
    assert {p for p, _ in rows["val"]} == {"pizza/0", "ramen/0"}
    assert "apple_pie/1" not in {p for p, _ in rows["train"]} and len(rows["train"]) == 24 - 3
    assert not {p for p, _ in rows["train"] + rows["val"]} & set(src.ids("test"))


def test_folder_source_matches_zip(food_zip, tmp_path):
    root = tmp_path / "kaggle" / "food41"
    with zipfile.ZipFile(food_zip) as z:
        z.extractall(root)
    a, b = cl.Source(food_zip), cl.Source(tmp_path / "kaggle")
    assert a.ids("train") == b.ids("train") and a.classes() == b.classes()
    assert np.array_equal(np.asarray(a.open("pizza/3")), np.asarray(b.open("pizza/3")))


def test_train_and_export_small(food_zip, tmp_path):
    result = cl.train(small("kecil", epochs=2, patience=5), food_zip, SPLIT, tmp_path / "out")
    folder = tmp_path / "out" / "kecil"
    assert {"best.pt", "history.csv", "curves.png", "result.json"} <= {p.name for p in folder.iterdir()}
    assert result["epochs_run"] == 2 and result["classes"] == CLASSES and result["val_photos"] == 3

    import onnxruntime as ort
    import torch

    meta = cl.export_onnx(folder, tmp_path / "m.onnx")
    model, _ = cl.load(folder)
    x = torch.randn(2, 3, 32, 32)
    want = torch.softmax(model(x), 1).detach().numpy()
    got = ort.InferenceSession(str(tmp_path / "m.onnx")).run(None, {"image": x.numpy()})[0]
    assert meta["names"] == CLASSES and np.allclose(got, want, atol=1e-4)
    assert json.loads((tmp_path / "m.json").read_text())["size"] == 32


def test_store_half_keeps_values(tmp_path):
    """Weights that fit in 16 bits are stored that way; others stay 32-bit. The output does not change at all."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    fits = rng.normal(size=(32, 32)).astype(np.float16).astype(np.float32)
    exact = rng.normal(size=(32, 32)).astype(np.float32)
    x, y = (helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 32]) for n in "xy")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "fits"], ["h"]), helper.make_node("MatMul", ["h", "exact"], ["y"])],
        "g", [x], [y], [numpy_helper.from_array(fits, "fits"), numpy_helper.from_array(exact, "exact")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    path, photo = tmp_path / "m.onnx", {"x": rng.normal(size=(1, 32)).astype(np.float32)}
    onnx.save(model, str(path))
    before = ort.InferenceSession(str(path)).run(None, photo)[0]
    cl.store_half(path)
    after = ort.InferenceSession(str(path)).run(None, photo)[0]
    types = {w.name: w.data_type for w in onnx.load(str(path)).graph.initializer}
    assert np.array_equal(before, after)
    assert types == {"fits_half": TensorProto.FLOAT16, "exact": TensorProto.FLOAT}


def test_training_resumes_after_crash(food_zip, tmp_path, monkeypatch):
    real, calls = cl.evaluate, []

    def dies_on_second_epoch(*a):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("CUDA error: misaligned address")
        return real(*a)

    monkeypatch.setattr(cl, "evaluate", dies_on_second_epoch)
    with pytest.raises(RuntimeError):
        cl.train(small("r"), food_zip, SPLIT, tmp_path)
    first = pd.read_csv(tmp_path / "r" / "history.csv")
    assert len(first) == 1
    result = cl.train(small("r", channels_last=False, amp=False), food_zip, SPLIT, tmp_path)  # other settings, still resumes
    history = pd.read_csv(tmp_path / "r" / "history.csv")
    assert result["epochs_run"] == 3 and history["epoch"].tolist() == [1, 2, 3] and len(calls) == 4
    assert history.iloc[0].equals(first.iloc[0]) and not (tmp_path / "r" / "last.pt").exists()


def test_run_all_falls_back_to_next_mode(food_zip, tmp_path, monkeypatch, capfd):
    split = tmp_path / "split.json"
    split.write_text(json.dumps(SPLIT))
    monkeypatch.setattr(cl, "MODES", ({"setelan_rusak": 1}, {"channels_last": False}))
    results = cl.run_all([small("x", epochs=1), small("y", epochs=1)], food_zip, split, tmp_path / "out")
    assert [r["config"]["name"] for r in results] == ["x", "y"] and not results[0]["config"]["channels_last"]
    assert capfd.readouterr().out.count("process died") == 2


def test_run_all_reports_only_finished(food_zip, tmp_path, monkeypatch):
    split = tmp_path / "split.json"
    split.write_text(json.dumps(SPLIT))
    monkeypatch.setattr(cl, "MODES", ({"setelan_rusak": 1},))
    assert cl.run_all([small("x", epochs=1)], food_zip, split, tmp_path / "out") == []
