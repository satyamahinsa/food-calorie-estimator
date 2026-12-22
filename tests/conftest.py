"""Shared helpers for the data and model tests."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def needs(*paths: Path):
    """Skip a test when local-only files (raw data, cached predictions) are missing, as in a fresh clone."""
    missing = [p.relative_to(ROOT).as_posix() for p in paths if not p.exists()]
    return pytest.mark.skipif(bool(missing), reason=f"local-only files missing: {', '.join(missing)}")
