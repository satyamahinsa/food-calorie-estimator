"""Performance checks on this laptop's CPU against the budget in CLAUDE.md ("a few seconds per photo")."""

import statistics
import subprocess
import sys
import time

import pytest

from backend.tests.helpers import ROOT, encode, noise, post

BUDGET_S = 2.0  # per photo, end to end through the API, model on CPU


def test_analyze_latency_within_budget(real_client):
    """A visitor waits for one request; the median over 10 phone-sized photos must stay under 2 s."""
    photos = [encode(noise((1024, 768), seed=i), "JPEG", quality=85) for i in range(10)]
    post(real_client, photos[0])  # warm-up
    times = []
    for data in photos:
        t = time.perf_counter()
        assert post(real_client, data).status_code == 200
        times.append(time.perf_counter() - t)
    print(f"median {statistics.median(times):.3f} s, max {max(times):.3f} s")
    assert statistics.median(times) < BUDGET_S and max(times) < 2 * BUDGET_S


def test_cold_start_loads_model_and_table_quickly():
    """A sleeping free-tier server pays this on every wake-up; loading must take under 15 s."""
    code = ("import time; t=time.perf_counter(); from fastapi.testclient import TestClient; "
            "from backend.app.main import app\nwith TestClient(app) as c: assert c.get('/api/health').status_code == 200\n"
            "print(round(time.perf_counter()-t, 2))")
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120, check=False)
    assert run.returncode == 0, run.stderr[-600:]
    print("startup", run.stdout.strip(), "s")
    assert float(run.stdout.strip().splitlines()[-1]) < 15


@pytest.mark.skipif(sys.platform != "win32", reason="peak memory is read through a Windows counter")
def test_extreme_aspect_ratio_memory_stays_bounded():
    """A tiny 8000x2 PNG must not make one request allocate hundreds of MB (cheap denial-of-service)."""
    code = (
        "import io, psutil\nfrom PIL import Image\nfrom backend.app.images import read_image\n"
        "from src.recognize import Recognizer\n"
        "m = Recognizer('models/classifier.onnx'); p = psutil.Process()\n"
        "buf = io.BytesIO(); Image.new('RGB', (8000, 2), 'orange').save(buf, 'PNG')\n"
        "m.probs(Image.new('RGB', (400, 300)))\n"
        "base = p.memory_info().peak_wset if hasattr(p.memory_info(), 'peak_wset') else 0\n"
        "img, _ = read_image(buf.getvalue()); m.probs(img)\n"
        "peak = p.memory_info().peak_wset if hasattr(p.memory_info(), 'peak_wset') else 0\n"
        "print(len(buf.getvalue()), img.size, round((peak - base) / 2**20))\n")
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120, check=False)
    assert run.returncode == 0, run.stderr[-600:]
    size, *_, extra_mb = run.stdout.split()
    print("file bytes", size, "extra peak MB", extra_mb)
    assert int(extra_mb) < 150, f"{size}-byte upload raised peak memory by {extra_mb} MB"
