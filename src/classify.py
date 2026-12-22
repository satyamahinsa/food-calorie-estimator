"""Food-101 classifier training: one dish name per photo.

This module stands alone (torch, torchvision, Pillow, matplotlib) so `src.kaggle` can copy it whole into
the Kaggle notebook. Locally it is used for small tests and the ONNX export.
Photos are read from an extracted folder (Kaggle) or straight from the zip (local).
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import random
import signal
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
RESIZE_RATIO = 256 / 224  # short side before the center crop; used in training and in the ONNX metadata for the backend
ARCHS = {  # ImageNet weights from torchvision
    "efficientnet_b0": (models.efficientnet_b0, "IMAGENET1K_V1"),
    "convnext_tiny": (models.convnext_tiny, "IMAGENET1K_V1"),
}


@dataclass
class Config:
    """One experiment. Fields in RUNTIME may change when resuming; the others must match last.pt."""

    name: str
    arch: str
    size: int = 224
    epochs: int = 30
    patience: int = 4  # stop when validation accuracy has not improved for this many epochs
    batch: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup: float = 1.0  # epochs
    label_smoothing: float = 0.1
    seed: int = 0
    workers: int = 4
    pretrained: bool = True
    classes: int | None = None  # small tests only: use the first n classes
    limit: int | None = None  # small tests only: photos per class
    amp: bool = True  # half precision on the GPU
    channels_last: bool = True


# Tried in order by run_all when the process dies (for example a CUDA error); training resumes from the last epoch.
MODES = ({}, {"channels_last": False}, {"channels_last": False, "amp": False})
RUNTIME = ("amp", "channels_last", "workers")  # may differ when resuming


# ---------- Data ----------

class Source:
    """Class list, official split, and photo reader."""

    def __init__(self, path: str | Path):
        path = Path(path)
        self.zip, self.images, self._z = None, None, None
        if path.is_file():
            self.zip = path
            self.meta = {n: self._zip().read(f"meta/meta/{n}").decode() for n in ("classes.txt", "train.txt", "test.txt")}
        else:
            meta, self.images = locate(path)
            self.meta = {n: (meta / n).read_text(encoding="utf-8") for n in ("classes.txt", "train.txt", "test.txt")}

    def _zip(self) -> zipfile.ZipFile:
        """The zip is opened once per data-loader process (a ZipFile object cannot be shared between processes)."""
        if self._z is None:
            self._z = zipfile.ZipFile(self.zip)
        return self._z

    def __getstate__(self):
        """When sent to a loader process, the open zip is left behind; that process opens its own."""
        return {**self.__dict__, "_z": None}

    def classes(self) -> list[str]:
        """The 101 class names, in classes.txt order (this order = label index)."""
        return self.meta["classes.txt"].split()

    def ids(self, split: str) -> list[str]:
        """Photos in the official `split` ("train" or "test"), as "class/number"."""
        return self.meta[f"{split}.txt"].split()

    def open(self, photo: str) -> Image.Image:
        """One photo as an RGB image, from the zip or a folder."""
        if self.zip:
            return Image.open(io.BytesIO(self._zip().read(f"images/{photo}.jpg"))).convert("RGB")
        return Image.open(self.images / f"{photo}.jpg").convert("RGB")


def locate(base: Path) -> tuple[Path, Path]:
    """Find the meta folder (classes.txt, train.txt) and the images folder under `base`."""
    for d, sub, files in os.walk(base):
        sub[:] = sorted(s for s in sub if s != "images")
        if {"classes.txt", "train.txt", "test.txt"} <= set(files):
            meta = Path(d)
            for up in (meta.parent, meta.parent.parent):
                if (up / "images").is_dir():
                    return meta, up / "images"
    raise FileNotFoundError(f"Food-101 not found under {base}")


def splits(src: Source, split: dict, cfg: Config) -> tuple[list[str], dict[str, list[tuple[str, int]]]]:
    """Classes and (photo, class) lists for train and val. The official test photos are not touched here."""
    classes = src.classes()[: cfg.classes] if cfg.classes else src.classes()
    index, drop, val = {c: i for i, c in enumerate(classes)}, set(split["drop"]), set(split["val"])
    out = {"train": [], "val": []}
    for photo in src.ids("train"):
        c = photo.split("/")[0]
        if c in index and photo not in drop:
            out["val" if photo in val else "train"].append((photo, index[c]))
    if cfg.limit:
        for k, rows in out.items():
            kept, count = [], [0] * len(classes)
            for photo, label in rows:
                if count[label] < cfg.limit:
                    kept.append((photo, label))
                    count[label] += 1
            out[k] = kept
    return classes, out


def transforms(size: int, train: bool) -> v2.Compose:
    """Train: random crop, flip, TrivialAugment. Validation: short side to size x RESIZE_RATIO, center crop."""
    tail = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    if train:
        crop = v2.RandomResizedCrop(size, scale=(0.35, 1.0), antialias=True)
        return v2.Compose([crop, v2.RandomHorizontalFlip(), v2.TrivialAugmentWide(), *tail])
    return v2.Compose([v2.Resize(round(size * RESIZE_RATIO), antialias=True), v2.CenterCrop(size), *tail])


class Photos(Dataset):
    """PyTorch dataset: (photo tensor after `tf`, class index) for each (photo, class) row."""

    def __init__(self, src: Source, rows: list[tuple[str, int]], tf):
        self.src, self.rows, self.tf = src, rows, tf

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        photo, label = self.rows[i]
        return self.tf(self.src.open(photo)), label


def _loaders(cfg: Config, src: Source, rows: dict, device: torch.device, gen: torch.Generator) -> tuple[DataLoader, DataLoader]:
    """Data loaders for training (shuffled, augmented) and validation (in order, batches twice as large)."""
    common = {"num_workers": cfg.workers, "pin_memory": device.type == "cuda", "persistent_workers": cfg.workers > 0}
    train_dl = DataLoader(Photos(src, rows["train"], transforms(cfg.size, True)), cfg.batch, shuffle=True, drop_last=True,
                          generator=gen, **common)
    val_dl = DataLoader(Photos(src, rows["val"], transforms(cfg.size, False)), cfg.batch * 2, **common)
    return train_dl, val_dl


# ---------- Model and training steps ----------

def build(arch: str, n: int, pretrained: bool) -> nn.Module:
    """A torchvision architecture with its last classification layer replaced for `n` classes."""
    fn, weights = ARCHS[arch]
    model = fn(weights=weights if pretrained else None)
    head = model.classifier[-1]
    model.classifier[-1] = nn.Linear(head.in_features, n)
    return model


def schedule(step: int, total: int, warmup: int) -> float:
    """Learning-rate factor: rises linearly during warmup, then falls along a cosine."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


@dataclass
class _Trainer:
    """Model and optimizer of one training run, grouped so the steps below need fewer arguments."""

    model: nn.Module
    opt: torch.optim.Optimizer
    sched: torch.optim.lr_scheduler.LambdaLR
    scaler: torch.amp.GradScaler


def _trainer(cfg: Config, classes: int, batches: int, device: torch.device, layout, amp: bool) -> _Trainer:
    """A new model, AdamW, a per-step warmup + cosine schedule, and a gradient scaler for half precision."""
    model = build(cfg.arch, classes, cfg.pretrained).to(device, memory_format=layout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps, warmup = cfg.epochs * batches, max(1, round(cfg.warmup * batches))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: schedule(s, steps, warmup))
    return _Trainer(model, opt, sched, torch.amp.GradScaler(device.type, enabled=amp))


def _resume(last: Path, key: dict, t: _Trainer, device: torch.device, amp: bool) -> tuple[list[dict], float, int]:
    """Resume from last.pt when the config matches. Returns (history, best accuracy, best epoch)."""
    if not last.exists():
        return [], -1.0, 0
    state = torch.load(last, map_location=device, weights_only=True)
    if state["key"] != key:
        return [], -1.0, 0
    t.model.load_state_dict(state["model"])
    t.opt.load_state_dict(state["opt"])
    t.sched.load_state_dict(state["sched"])
    if amp and state["scaler"]:
        t.scaler.load_state_dict(state["scaler"])
    return state["history"], state["best"], state["best_epoch"]


def _train_epoch(cfg: Config, t: _Trainer, loader: DataLoader, loss_fn: nn.Module, device: torch.device, layout, amp: bool,
                 epoch: int, started: float, log_every: int) -> float:
    """One pass over the training data; returns the mean loss per photo."""
    t.model.train()
    total, seen = 0.0, 0
    for i, (x, y) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True, memory_format=layout)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp):
            loss = loss_fn(t.model(x), y)
        t.opt.zero_grad(set_to_none=True)
        t.scaler.scale(loss).backward()
        t.scaler.step(t.opt)
        t.scaler.update()
        t.sched.step()
        total, seen = total + loss.item() * len(y), seen + len(y)
        if i % log_every == 0:
            rate = seen / (time.time() - started)
            print(f"{cfg.name}: epoch {epoch} batch {i}/{len(loader)} loss {total / seen:.3f} {rate:.0f} photos/s", flush=True)
    return total / max(seen, 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool = True) -> dict[str, float]:
    """Loss, first-guess accuracy, and top-five accuracy on the validation data."""
    model.eval()
    loss, top1, top5, n = 0.0, 0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            out = model(x)
        loss += nn.functional.cross_entropy(out.float(), y, reduction="sum").item()
        best = out.topk(min(5, out.shape[1]), 1).indices
        top1 += (best[:, 0] == y).sum().item()
        top5 += (best == y[:, None]).any(1).sum().item()
        n += len(y)
    return {"val_loss": loss / n, "val_top1": top1 / n, "val_top5": top5 / n}


def plot(history: list[dict], path: Path) -> None:
    """Plot of loss (train and validation) and validation accuracy per epoch, to watch training."""
    import matplotlib  # here so the Agg backend is set before pyplot loads, in child processes too

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e = [h["epoch"] for h in history]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    a.plot(e, [h["train_loss"] for h in history], label="train")
    a.plot(e, [h["val_loss"] for h in history], label="validation")
    a.set(xlabel="epoch", ylabel="loss")
    a.legend()
    b.plot(e, [h["val_top1"] for h in history], label="top-1")
    b.plot(e, [h["val_top5"] for h in history], label="top-5")
    b.set(xlabel="epoch", ylabel="validation accuracy", ylim=(0, 1))
    b.legend()
    for ax in (a, b):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _save_epoch(folder: Path, t: _Trainer, key: dict, history: list[dict], best: float, best_epoch: int) -> None:
    """Write best.pt (when this epoch is the best), history.csv, curves.png, and last.pt for resuming."""
    if best_epoch == history[-1]["epoch"]:
        weights = {k: v.half() if v.is_floating_point() else v for k, v in t.model.state_dict().items()}
        torch.save(weights, folder / "best.pt")
    with open(folder / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[-1]))
        w.writeheader()
        w.writerows(history)
    plot(history, folder / "curves.png")
    tmp = folder / "last.tmp"  # written to another file first, so last.pt is never half written
    torch.save({"key": key, "model": t.model.state_dict(), "opt": t.opt.state_dict(), "sched": t.sched.state_dict(),
                "scaler": t.scaler.state_dict(), "history": history, "best": best, "best_epoch": best_epoch}, tmp)
    os.replace(tmp, folder / "last.pt")


def seed_all(seed: int) -> None:
    """Fixed seed for Python random and PyTorch (CPU and every GPU)."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(cfg: Config, data: str | Path, split: dict, out: str | Path, deadline: float | None = None,
          log_every: int = 100) -> dict:
    """Train one model on one GPU (or the CPU). Writes to `out/<name>/`: best.pt, history.csv, curves.png, result.json.

    Every epoch is saved to last.pt; run again with the same config and training resumes from there.

    `deadline` (a time.time() value) stops training before the next epoch when there is likely not enough time left.
    """
    # Setup: data, device, model.
    seed_all(cfg.seed)
    folder = Path(out) / cfg.name
    folder.mkdir(parents=True, exist_ok=True)
    src = Source(data)
    classes, rows = splits(src, split, cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator().manual_seed(cfg.seed)
    train_dl, val_dl = _loaders(cfg, src, rows, device, gen)
    layout = torch.channels_last if cfg.channels_last else torch.contiguous_format
    amp = cfg.amp and device.type == "cuda"
    t = _trainer(cfg, len(classes), len(train_dl), device, layout, amp)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"{cfg.name}: {cfg.arch}, {len(classes)} classes, train {len(rows['train'])}, validation {len(rows['val'])}, "
          f"device {gpu}, precision {'half' if amp else 'full'}, channels_last {cfg.channels_last}", flush=True)

    # Resume from the last epoch when last.pt exists with the same config.
    key = {k: v for k, v in asdict(cfg).items() if k not in RUNTIME}
    last = folder / "last.pt"
    history, best, best_epoch = _resume(last, key, t, device, amp)
    if history:
        print(f"{cfg.name}: resumed after epoch {len(history)}", flush=True)

    # Epoch loop with automatic stopping: no progress for `patience` epochs, or time nearly up.
    stop = "max epochs"
    for epoch in range(len(history) + 1, cfg.epochs + 1):
        if history and epoch - 1 - best_epoch >= cfg.patience:
            stop = f"no progress for {cfg.patience} epochs"
            break
        started = time.time()
        gen.manual_seed(cfg.seed * 1000 + epoch)  # the photo order per epoch is the same even when training resumes
        if deadline and history and started + history[-1]["seconds"] * 1.1 > deadline:
            stop = "time limit"
            break
        train_loss = _train_epoch(cfg, t, train_dl, loss_fn, device, layout, amp, epoch, started, log_every)
        row = {"epoch": epoch, "train_loss": train_loss, **evaluate(t.model, val_dl, device, cfg.amp),
               "lr": t.opt.param_groups[0]["lr"], "seconds": time.time() - started}
        history.append(row)
        if row["val_top1"] > best:
            best, best_epoch = row["val_top1"], epoch
        _save_epoch(folder, t, key, history, best, best_epoch)
        print(f"{cfg.name}: epoch {epoch} done, loss {row['train_loss']:.3f} | val top-1 {row['val_top1']:.4f} "
              f"top-5 {row['val_top5']:.4f} | {row['seconds'] / 60:.1f} min{' | best' if best_epoch == epoch else ''}",
              flush=True)
    else:  # loop ended without break: check once more whether the last epoch made no progress
        if len(history) - best_epoch >= cfg.patience:
            stop = f"no progress for {cfg.patience} epochs"

    # Final result; last.pt is removed because training is done.
    result = {"config": asdict(cfg), "classes": classes, "train_photos": len(rows["train"]), "val_photos": len(rows["val"]),
              "best_epoch": best_epoch, **{k: history[best_epoch - 1][k] for k in ("val_top1", "val_top5", "val_loss")},
              "epochs_run": len(history), "stopped": stop, "minutes": sum(h["seconds"] for h in history) / 60,
              "device": gpu, "torch": torch.__version__}
    (folder / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    last.unlink(missing_ok=True)
    print(f"{cfg.name} done ({stop}): best epoch {best_epoch}, val top-1 {result['val_top1']:.4f}", flush=True)
    return result


# ---------- Running several experiments ----------

def _relay(stream) -> None:
    """Forward a child process's output line by line to the notebook output."""
    for line in stream:
        print(line, end="", flush=True)


def _attempts(cfg: Config, gpu: int | None, data: str | Path, split: str | Path, out: str | Path, deadline: float | None) -> bool:
    """Run `train` in its own process; if the process dies, retry with the next settings in MODES."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    for mode in MODES:
        job = json.dumps({"config": {**asdict(cfg), **mode}, "data": str(data), "split": str(split), "out": str(out),
                          "deadline": deadline})
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), job], env=env, text=True, encoding="utf-8",
                                errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                start_new_session=os.name == "posix")
        reader = threading.Thread(target=_relay, args=(proc.stdout,), daemon=True)
        reader.start()
        code = proc.wait()
        if code and os.name == "posix":  # leftover photo loaders hold on to stdout and memory
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        reader.join(30)
        if code == 0:
            return True
        print(f"{cfg.name}: process died (code {proc.returncode}) with settings {mode or 'default'}", flush=True)
    return False


def run_all(configs: list[Config], data: str | Path, split: str | Path, out: str | Path,
            deadline: float | None = None) -> list[dict]:
    """One model per GPU, each in its own process; without a second GPU, one after another. Returns the runs that finished.

    nn.DataParallel is avoided on purpose: on Kaggle T4 x2, combined with half precision, it dies with "misaligned address".
    """
    gpus = torch.cuda.device_count()
    if gpus > 1:
        threads = [threading.Thread(target=_attempts, args=(c, i % gpus, data, split, out, deadline))
                   for i, c in enumerate(configs)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    else:
        for c in configs:
            _attempts(c, 0 if gpus else None, data, split, out, deadline)
    done = [Path(out) / c.name / "result.json" for c in configs]
    return [json.loads(p.read_text(encoding="utf-8")) for p in done if p.exists()]


# ---------- Export ----------

def load(folder: str | Path) -> tuple[nn.Module, dict]:
    """The model from `train` output (best.pt + result.json), in float32 on the CPU."""
    folder = Path(folder)
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    model = build(result["config"]["arch"], len(result["classes"]), pretrained=False)
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return model.eval(), result


def store_half(path: str | Path) -> None:
    """Store the weights of an .onnx file as 16-bit numbers, converted back to 32-bit when the model is loaded.

    best.pt already holds 16-bit weights, so this halves the file (ConvNeXt-Tiny then fits GitHub's limit of 100 MB) and
    the results stay identical. A weight that would lose precision is left as it is.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(path))
    graph, weights, casts = model.graph, [], []
    for w in graph.initializer:
        full = numpy_helper.to_array(w)
        if full.dtype == np.float32 and full.size > 256:  # small ones save nothing
            with np.errstate(over="ignore"):
                half = full.astype(np.float16)
            if np.array_equal(half.astype(np.float32), full):
                casts.append(helper.make_node("Cast", [f"{w.name}_half"], [w.name], to=TensorProto.FLOAT))
                w = numpy_helper.from_array(half, f"{w.name}_half")
        weights.append(w)
    nodes = [*casts, *graph.node]
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(weights)
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def export_onnx(folder: str | Path, path: str | Path) -> dict:
    """Export to ONNX (output: probabilities) and write the metadata next to the .onnx file."""
    model, result = load(folder)
    size = result["config"]["size"]
    wrapped = nn.Sequential(model, nn.Softmax(1)).eval()
    torch.onnx.export(wrapped, torch.zeros(1, 3, size, size), str(path), input_names=["image"], output_names=["probs"],
                      dynamic_axes={"image": {0: "n"}, "probs": {0: "n"}}, opset_version=17, dynamo=False)
    store_half(path)
    meta = {"names": result["classes"], "size": size, "resize": round(size * RESIZE_RATIO), "mean": MEAN, "std": STD,
            "arch": result["config"]["arch"], "version": result["config"]["name"]}
    Path(path).with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8", newline="\n")
    return meta


if __name__ == "__main__":  # called by run_all
    _job = json.loads(sys.argv[1])
    train(Config(**_job["config"]), _job["data"], json.loads(Path(_job["split"]).read_text(encoding="utf-8")), _job["out"],
          _job["deadline"])
