"""No secrets and no unsafe code in the files that go to GitHub."""

import re

from conftest import ROOT

SKIP_DIRS = {".venv", "node_modules", "data", "models", "__pycache__", ".git", ".tidy", "code-review", "qa"}


def source_files(exts=(".py", ".ts", ".tsx", ".json", ".yaml", ".yml", ".toml", ".md", ".txt", ".ipynb", ".cfg")):
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in exts and not SKIP_DIRS & set(p.relative_to(ROOT).parts):
            yield p


def test_no_secrets_committed():
    """No API keys, tokens or private keys in the files that would be pushed to GitHub."""
    patterns = {
        "aws key": r"AKIA[0-9A-Z]{16}", "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        "github token": r"gh[pousr]_[A-Za-z0-9]{36}", "hugging face token": r"hf_[A-Za-z0-9]{30,}",
        "openai/anthropic key": r"sk-(ant-)?[A-Za-z0-9_-]{20,}", "kaggle key": r'"key"\s*:\s*"[0-9a-f]{32}"',
        "password": r"(?i)password\s*=\s*['\"][^'\"]{4,}['\"]",
    }
    hits = [(str(p.relative_to(ROOT)), kind) for p in source_files() for kind, rx in patterns.items()
            if re.search(rx, p.read_text(encoding="utf-8", errors="ignore"))]
    assert not hits, hits  # file names only; values are never printed
    assert not list(ROOT.glob(".env*")) and not list(ROOT.glob("**/kaggle.json"))


def test_no_unsafe_deserialization_or_eval():
    """User or downloaded data must never reach pickle, eval/exec, unsafe yaml or full torch.load."""
    bad = {
        "pickle.load": r"\bpickle\.loads?\(", "eval/exec": r"(?<![\w.])(eval|exec)\(",
        "yaml.load": r"\byaml\.load\((?![^)]*SafeLoader)",
        "torch.load without weights_only": r"torch\.load\((?![^)]*weights_only=True)",
        "allow_pickle": r"allow_pickle\s*=\s*True",
    }
    hits = [(str(p.relative_to(ROOT)), k) for p in source_files((".py",)) for k, rx in bad.items()
            if re.search(rx, p.read_text(encoding="utf-8"))]
    assert not hits, hits
