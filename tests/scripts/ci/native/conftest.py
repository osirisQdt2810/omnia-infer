"""A throwaway checkout of native modules, for the ``scripts/ci/native`` tests."""

from __future__ import annotations

from pathlib import Path

import pytest


def write(root: Path, folder: str, text: str) -> Path:
    path = root / folder / "ci.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


RUST = '''toolchain = "rust"
os = ["ubuntu", "macos", "windows"]
paths = ["src/omnia_infer/core/kv_keys/**"]
[commands]
format = ["cargo fmt --check"]
test = ["cargo test"]
check = [{ run = "linux only", os = ["ubuntu"] }]
'''
GO = '''toolchain = "go"
os = ["ubuntu"]
[commands]
test = ["go test ./..."]
'''
PYTHON = '''toolchain = "python"
os = ["ubuntu", "macos"]
isolated = true
paths = ["extensions/**"]
[commands]
test = ["python -m pytest"]
'''


@pytest.fixture
def repo(tmp_path):
    write(tmp_path, "native/rust/kv-keys", RUST)
    write(tmp_path, "native/go/worker", GO)
    write(tmp_path, "extensions/kernels", PYTHON)
    write(tmp_path, "extensions/mlx", PYTHON.replace('"ubuntu", ', ""))
    write(tmp_path, "elsewhere/thing", GO)  # not where descriptors live: never found
    return tmp_path


class FakeRunner:
    """A runner whose listed modules fail."""

    def __init__(self, failing=()):
        self.failing = set(failing)
        self.ran = []

    def run(self, module):
        from scripts.ci.native.check.runner import Outcome

        self.ran.append(module.name)
        if module.name in self.failing:
            return Outcome(module.name, False, 0.0, "test", "boom")
        return Outcome(module.name, True, 0.0)
