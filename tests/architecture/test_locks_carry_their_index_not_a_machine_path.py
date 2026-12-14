"""Every checked-in pip lock under ``src/omnia_infer/inference/engines/locks/`` (§2.6):

- never carries one machine's absolute path in a header comment -- this repo is public
  (``--custom-compile-command``, ``scripts/deps/lock_engines.py``);
- a lock pinned to a local version (``+cu126``, ``+cpu``, ``+rocm*`` -- a wheel index-specific
  build) always records the ``--extra-index-url`` it was resolved against (``--emit-index-url``),
  or the installer's pip, restricted to the lock file alone, never sees that index and refuses
  the pin outright ("No matching distribution found" -- 0.6.3's own bug, PyPI alone has no
  ``+cu126``/``+cpu`` build of anything).
"""

from __future__ import annotations

import re

import pytest

from tests.helpers import LOCK_ENGINES as lock_engines

_LOCK_PATHS = sorted(lock_engines.LOCKS.glob("*/*.txt"))
_ABSOLUTE_PATH_MARKERS = ("/Users/", "/home/", "C:\\")
_LOCAL_VERSION = re.compile(r"==\S+\+(cu\d+|cpu|rocm\w*)\b")


def _id(path):
    return str(path.relative_to(lock_engines.ROOT))


@pytest.mark.parametrize("path", _LOCK_PATHS, ids=_id)
def test_a_lock_carries_no_machine_path(path):
    text = path.read_text(encoding="utf-8")
    assert not any(marker in text for marker in _ABSOLUTE_PATH_MARKERS), (
        f"{_id(path)} carries an absolute path in a public repo")


@pytest.mark.parametrize("path", _LOCK_PATHS, ids=_id)
def test_a_lock_pinned_to_a_local_version_records_its_index(path):
    text = path.read_text(encoding="utf-8")
    if _LOCAL_VERSION.search(text):
        assert "--extra-index-url" in text, (
            f"{_id(path)} pins a +local version but names no --extra-index-url; pip, "
            "restricted to the lock file alone, will never find it on PyPI")
