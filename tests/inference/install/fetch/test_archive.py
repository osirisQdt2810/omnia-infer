"""Archive: unpacking stays inside the destination, and valid relative links survive."""

from __future__ import annotations

import io
import os
import tarfile
from pathlib import Path

import pytest

from omnia_infer.inference.install.fetch import archive as archive_module
from omnia_infer.inference.install.fetch.archive import (
    Archive,
    UnsafeArchive,
    _data_filter_is_sound,
)


def _tar(path: Path, members: list[tuple[str, str | None, bytes]]) -> Path:
    with tarfile.open(path, "w:gz") as bundle:
        for name, link, data in members:
            info = tarfile.TarInfo(name)
            if link is None:
                info.size = len(data)
                bundle.addfile(info, io.BytesIO(data))
            else:
                info.type = tarfile.SYMTYPE
                info.linkname = link
                bundle.addfile(info)
    return path


class TestDataFilterSoundness:
    @pytest.mark.parametrize("version, sound", [
        ((3, 10, 12), False), ((3, 10, 13), True), ((3, 11, 4), False), ((3, 11, 5), True),
        ((3, 12, 0), True), ((3, 13, 1), True), ((3, 9, 18), False),
    ])
    def test_versions_with_the_link_bug_are_known(self, version, sound):
        assert _data_filter_is_sound(version) is sound


@pytest.fixture(params=["data", "tar"])
def filter_branch(request, monkeypatch):
    """Both extraction paths: the sound ``data`` filter, and the ``tar`` fallback a gh-107845
    interpreter takes (CI's interpreters are all fixed, so the fallback is forced here)."""
    if request.param == "tar":
        monkeypatch.setattr(archive_module, "_data_filter_is_sound", lambda *_: False)
    return request.param


class TestUntar:
    @pytest.mark.skipif(
        os.name == "nt", reason="Windows: a tar symlink with a POSIX relative target lands as a "
        "link Windows cannot open (OSError 22), or not at all without the symlink privilege; "
        "python-build-standalone's Windows build carries no share/terminfo links")
    def test_a_link_to_a_sibling_folder_unpacks(self, tmp_path, filter_branch):
        # python-build-standalone's own layout: share/terminfo/1/1178 -> ../a/adm1178
        archive = _tar(tmp_path / "py.tar.gz", [
            ("python/share/terminfo/a/adm1178", None, b"entry"),
            ("python/share/terminfo/1/1178", "../a/adm1178", b""),
        ])
        dest = tmp_path / "out"
        Archive(archive).unpack(dest)
        assert (dest / "python/share/terminfo/1/1178").read_bytes() == b"entry"

    def test_a_link_out_of_the_destination_is_refused(self, tmp_path, filter_branch):
        archive = _tar(tmp_path / "bad.tar.gz", [("python/evil", "../../outside", b"")])
        with pytest.raises(UnsafeArchive):
            Archive(archive).unpack(tmp_path / "out")
        assert not (tmp_path / "out" / "python").exists()

    def test_the_fallback_drops_the_archives_owner(self, tmp_path, monkeypatch):
        monkeypatch.setattr(archive_module, "_data_filter_is_sound", lambda *_: False)
        seen = []
        real = archive_module._owner_free_tar_filter

        def spy(member, dest_path):
            out = real(member, dest_path)
            seen.append((out.uid, out.gid, out.uname, out.gname))
            return out

        monkeypatch.setattr(archive_module, "_owner_free_tar_filter", spy)
        archive = _tar(tmp_path / "py.tar.gz", [("python/bin/x", None, b"x")])
        Archive(archive).unpack(tmp_path / "out")
        assert seen == [(None, None, None, None)]
        assert (tmp_path / "out/python/bin/x").read_bytes() == b"x"
