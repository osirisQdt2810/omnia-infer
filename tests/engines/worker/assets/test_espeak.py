"""``EspeakDataPath``: espeak-ng gets a path short enough for its buffer."""

from __future__ import annotations

import os
import shutil

import pytest

from omnia_infer.engines.worker.assets.espeak import EspeakDataPath
from tests.engines.conftest import long_data_dir as _long_data_dir


def test_a_long_data_path_is_handed_over_short_under_the_default_root(tmp_path, default_root):
    data = _long_data_dir(tmp_path)
    short = default_root.short(data)
    assert len(str(short)) < EspeakDataPath.MAX_CHARS
    assert (short / "phontab").read_bytes() == b"phonemes"
    assert short.parent == default_root.root.resolve()
    assert len(str(short.resolve())) < EspeakDataPath.MAX_CHARS  # what phonemizer passes on


def test_a_short_data_path_is_used_as_it_is(tmp_path):
    data = tmp_path / "espeak-ng-data"
    data.mkdir()
    if len(str(data.resolve())) >= EspeakDataPath.MAX_CHARS:
        pytest.skip("this machine's temp folder is itself too deep")
    assert EspeakDataPath(tmp_path / "root").short(data) == data.resolve()


def test_the_copy_is_stable_and_reused(tmp_path):
    data = _long_data_dir(tmp_path)
    paths = EspeakDataPath(tmp_path / "root")
    first = paths.short(data)
    assert paths.short(data) == first
    assert EspeakDataPath(tmp_path / "root").short(data) == first
    assert not first.is_symlink()


def test_a_rebuilt_env_gets_a_fresh_copy(tmp_path):
    data = _long_data_dir(tmp_path)
    paths = EspeakDataPath(tmp_path / "root")
    first = paths.short(data)
    shutil.rmtree(data)
    data.mkdir()
    (data / "phontab").write_bytes(b"newer")
    os.utime(data, ns=(1, 1))
    assert (paths.short(data) / "phontab").read_bytes() == b"newer"
    assert paths.short(data) != first


def test_two_envs_get_two_copies(tmp_path):
    one, two = _long_data_dir(tmp_path / "one"), _long_data_dir(tmp_path / "two")
    paths = EspeakDataPath(tmp_path / "root")
    assert paths.short(one) != paths.short(two)


@pytest.mark.skipif(not hasattr(os, "symlink") or os.name == "nt",
                    reason="POSIX: a shared temp folder another user could plant a link in")
def test_a_root_that_is_a_link_is_not_trusted(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    root = tmp_path / "root"
    root.symlink_to(elsewhere, target_is_directory=True)
    data = _long_data_dir(tmp_path)
    assert EspeakDataPath(root).short(data) == data.resolve()
