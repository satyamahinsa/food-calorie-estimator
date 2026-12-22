"""One command per stage: python -m src.run 01  (runs the notebook in a fresh kernel)."""

import sys

import nbformat
from nbclient import NotebookClient

from src.paths import REPORTS, ROOT


def main(stage: str) -> None:
    found = list((ROOT / "notebooks").glob(f"{stage}_*.ipynb"))
    if len(found) != 1:
        raise SystemExit(f"Unknown stage: {stage}. Choose 01 to 05.")
    nb = nbformat.read(found[0], as_version=4)
    try:
        NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    finally:  # the copy is saved on failure too, so the error can be seen
        out = REPORTS / "notebooks" / found[0].name
        out.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, out)
        print("written:", out.relative_to(ROOT))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
