"""Unpacking a fetched archive: nothing may land outside the folder it is unpacked in."""

from __future__ import annotations

import io
import tarfile
import zipfile

import pytest

from omnia_infer.managed.fetching import Archive, UnsafeArchive


def tar(path, *members):
    """``members``: (name, bytes) for a file, or (name, None, link target) for a symlink."""
    with tarfile.open(path, "w:gz") as bundle:
        for name, data, *link in members:
            info = tarfile.TarInfo(name)
            if link:
                info.type, info.linkname = tarfile.SYMTYPE, link[0]
                bundle.addfile(info)
            else:
                info.size, info.mode = len(data), 0o755
                bundle.addfile(info, io.BytesIO(data))
    return path


def zipped(path, *names):
    with zipfile.ZipFile(path, "w") as bundle:
        for name in names:
            bundle.writestr(name, b"x")
    return path


class TestTar:
    def test_files_and_links_inside_are_unpacked(self, tmp_path):
        archive = tar(tmp_path / "a.tar.gz", ("llama/llama-server", b"bin"),
                      ("llama/libggml.dylib", None, "libggml.1.dylib"),
                      ("llama/libggml.1.dylib", b"lib"))
        Archive(archive).unpack(tmp_path / "out")
        assert (tmp_path / "out" / "llama" / "llama-server").read_bytes() == b"bin"

    @pytest.mark.parametrize("name", ["../escape", "/etc/escape", "a/../../escape"])
    def test_a_member_outside_is_refused_before_anything_is_written(self, tmp_path, name):
        archive = tar(tmp_path / "a.tar.gz", ("ok", b"1"), (name, b"2"))
        with pytest.raises(UnsafeArchive):
            Archive(archive).unpack(tmp_path / "out")
        assert list((tmp_path / "out").iterdir()) == []

    def test_a_link_pointing_outside_is_refused(self, tmp_path):
        archive = tar(tmp_path / "a.tar.gz", ("llama/evil", None, "../../outside"))
        with pytest.raises(UnsafeArchive, match="outside"):
            Archive(archive).unpack(tmp_path / "out")


class TestZip:
    def test_files_inside_are_unpacked(self, tmp_path):
        Archive(zipped(tmp_path / "a.zip", "llama-server.exe", "ggml.dll")).unpack(tmp_path / "out")
        assert (tmp_path / "out" / "llama-server.exe").is_file()

    @pytest.mark.parametrize("name", ["../escape.dll", "/abs.dll", "C:/Windows/evil.dll"])
    def test_a_member_outside_is_refused(self, tmp_path, name):
        with pytest.raises(UnsafeArchive):
            Archive(zipped(tmp_path / "a.zip", "ok.dll", name)).unpack(tmp_path / "out")
        assert list((tmp_path / "out").iterdir()) == []
