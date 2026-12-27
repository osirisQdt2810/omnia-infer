"""A manifest of release kits and the files its members pin, for the ``scripts/build/bundle``
tests and the release's ``bundles`` command."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from omnia_infer.bootstrap.commands.tools.deps.manifest import Manifest

WORKER = b"\x7fELF a worker"
WHEEL = b"PK an extension wheel"
KV = b"PK the kv wheel, published on PyPI"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def kit_manifest(kv_url: str = "") -> Manifest:
    kv = (f'\n[[wheel]]\nid = "omnia-infer-kv"\norigin = "ours"\nsource = "native/rust/kv-keys"\n'
          f'install_into = ["engine:mlx"]\nurl = "{kv_url}"\nsize = {len(KV)}\n'
          f'sha256 = "{_sha(KV)}"\nplatforms = ["macos-arm64"]\n'
          'bundle = "omnia-infer-1.1.0-macos-arm64"\n'
          'path = "wheels/omnia_infer_kv-0.1.0-cp310-abi3-macosx_11_0_arm64.whl"\n'
          if kv_url else "")
    return Manifest.parse(f'''schema = 1
[[bundle]]
id = "omnia-infer-1.1.0-macos-arm64"
url = "https://example.org/v1.1.0/omnia-infer-1.1.0-macos-arm64.zip"
version = "1.1.0"
platform = "macos-arm64"

[[bundle]]
id = "omnia-infer-1.1.0-linux-x86_64"
url = "https://example.org/v1.1.0/omnia-infer-1.1.0-linux-x86_64.zip"
version = "1.1.0"
platform = "linux-x86_64"

[[artifact]]
id = "worker-macos"
size = {len(WORKER)}
sha256 = "{_sha(WORKER)}"
version = "1.1.0"
platforms = ["macos-arm64"]
bundle = "omnia-infer-1.1.0-macos-arm64"
path = "bin/worker"

[[wheel]]
id = "omnia-ext-x"
origin = "ours"
source = "extensions/x"
install_into = ["engine:mlx"]
size = {len(WHEEL)}
sha256 = "{_sha(WHEEL)}"
platforms = ["macos-arm64-metal"]
bundle = "omnia-infer-1.1.0-macos-arm64"
path = "wheels/omnia_ext_x-1.1.0-py3-none-any.whl"
''' + kv)


@pytest.fixture
def built(tmp_path) -> Path:
    folder = tmp_path / "built"
    folder.mkdir()
    (folder / "some-name-the-module-chose").write_bytes(WORKER)
    (folder / "omnia_ext_x-1.1.0-py3-none-any.whl").write_bytes(WHEEL)
    return folder


@pytest.fixture
def package_wheel(tmp_path) -> Path:
    wheel = tmp_path / "omnia_infer-1.1.0-py3-none-any.whl"
    wheel.write_bytes(b"PK omnia-infer itself")
    return wheel
