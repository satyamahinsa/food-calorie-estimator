"""Build notebooks/03_train_on_kaggle.ipynb: src/classify.py and the data split are embedded whole.

Run again after changing classify.py or configs/food101_split.json:
    python -m src.kaggle
"""

from __future__ import annotations

import base64
import gzip

import nbformat

from src.paths import FOOD101_SPLIT, ROOT

NOTEBOOK = ROOT / "notebooks" / "03_train_on_kaggle.ipynb"
SPLIT = FOOD101_SPLIT
HOURS = 11.0  # Kaggle sessions end at 12 hours; leave time to save the output

INTRO = """# 03 Train the classifier on Kaggle

This notebook **runs on Kaggle**, not on the laptop (on the laptop CPU one epoch takes about 2.5 hours).

1. Kaggle: **Create > New Notebook > File > Import Notebook**, pick this file.
2. **Add Input**: the `kmader/food41` dataset.
3. **Settings**: Accelerator **GPU T4 x2**, Internet **On** (to download the ImageNet weights from torchvision;
   needs a phone-verified account).
4. **Save Version > Save & Run All (Commit)**. The laptop can be closed; Kaggle keeps running.
5. When it is done, open that version, the **Output** tab, download `food101_runs.zip`,
   and put it in `models/food101/` in this project.

Two experiments run at the same time, one per GPU: **A** EfficientNet-B0 (cheap) and **B** ConvNeXt-Tiny (larger).
If either process dies, its training resumes automatically from the last epoch with safer settings.
Each stops on its own when validation accuracy has not improved for 4 epochs. The whole notebook stops before 11 hours.
The official test photos are not used here; they are evaluated in notebook 05 on the laptop."""

# Code of the training cell. __HOURS__ is replaced by a number when the notebook is built (no str.format, so braces stay plain).
RUN = """import json, os, time, zipfile
from pathlib import Path

import classify as cl

started = time.time()
deadline = started + __HOURS__ * 3600
DATA, SPLIT, OUT = Path("/kaggle/input"), Path("food101_split.json"), Path("/kaggle/working/runs")
workers = max(2, os.cpu_count() // 2)  # two models share the CPU for reading photos

experiments = [
    cl.Config("a_effnet_b0", "efficientnet_b0", batch=128, lr=1e-3, epochs=30, workers=workers),
    cl.Config("b_convnext_tiny", "convnext_tiny", batch=96, lr=4e-4, epochs=30, workers=workers),
]
results = cl.run_all(experiments, DATA, SPLIT, OUT, deadline)

with zipfile.ZipFile("/kaggle/working/food101_runs.zip", "w") as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and not p.name.startswith("last."):
            z.write(p, p.relative_to(OUT))
print("total", round((time.time() - started) / 3600, 2), "hours")
for r in results:
    print(r["config"]["name"], "top-1", round(r["val_top1"], 4), "top-5", round(r["val_top5"], 4),
          "| best epoch", r["best_epoch"], "of", r["epochs_run"], "|", r["stopped"])
missing = [c.name for c in experiments if c.name not in {r["config"]["name"] for r in results}]
if missing:
    print("NOT FINISHED:", missing, "- copy this log to Claude")"""

SHOW = """from IPython.display import Image, display

for p in sorted(OUT.glob("*/curves.png")):
    print(p.parent.name)
    display(Image(filename=str(p)))"""


def build() -> None:
    """Write the Kaggle notebook: instructions, GPU check, classify.py, the data split (gzip+base64), training, plots."""
    code = (ROOT / "src" / "classify.py").read_text(encoding="utf-8")
    packed = base64.b64encode(gzip.compress(SPLIT.read_bytes(), mtime=0)).decode()
    cells = [
        nbformat.v4.new_markdown_cell(INTRO),
        nbformat.v4.new_code_cell("!nvidia-smi --query-gpu=name,memory.total --format=csv\n!nproc; free -g | head -2"),
        nbformat.v4.new_markdown_cell("A copy of `src/classify.py` from the project repo."),
        nbformat.v4.new_code_cell("%%writefile classify.py\n" + code),
        nbformat.v4.new_markdown_cell(
            "The data split from `configs/food101_split.json` (validation photos and photos dropped from training)."),
        nbformat.v4.new_code_cell('import base64, gzip\nfrom pathlib import Path\n\n'
                                  f'Path("food101_split.json").write_bytes(gzip.decompress(base64.b64decode("{packed}")))'),
        nbformat.v4.new_code_cell(RUN.replace("__HOURS__", str(HOURS))),
        nbformat.v4.new_code_cell(SHOW),
    ]
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata.update({"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
    for i, c in enumerate(nb.cells):
        c["id"] = f"c{i:02d}"
    NOTEBOOK.write_text(nbformat.writes(nb) + "\n", encoding="utf-8", newline="\n")
    print("written:", NOTEBOOK.relative_to(ROOT), f"({NOTEBOOK.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    build()
