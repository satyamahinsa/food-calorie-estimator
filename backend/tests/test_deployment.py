"""The container and the backend code keep the deployment promises: no root, no datasets, no stored photos."""

import re

from backend.tests.helpers import ROOT


def test_container_runs_as_non_root_with_only_needed_files():
    """The deploy image must not run as root and must not copy datasets or the whole repo."""
    text = (ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^USER (?!root)\w+", text, re.MULTILINE)
    copies = re.findall(r"^COPY (.+)$", text, re.MULTILINE)
    assert not any(c.split()[0] == "." for c in copies)
    assert not any("data/raw" in c or "food41" in c for c in copies)


def test_no_photo_or_upload_storage_in_backend_code():
    """Rule 8: the backend has no database, upload folder, or image writes."""
    code = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "backend" / "app").glob("*.py"))
    for banned in (r"\.save\(", r"open\([^)]*['\"]w", "sqlite", "sqlalchemy", "UPLOAD", r"tempfile\.", r"write_bytes"):
        assert not re.search(banned, code), banned
    assert re.search(r"spool_max_size\s*=\s*settings\.MAX_BYTES", code)
