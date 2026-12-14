"""``BundleFetcher``: a member of a platform's release kit, taken from the kit fetched once per
version (or from the offline folder: the kit, or the member loose), extracted with stdlib
``zipfile`` only and verified by its pinned size and SHA-256."""

from __future__ import annotations

import contextlib
import hashlib
import io
import shutil
import subprocess
import zipfile

import pytest

from omnia_infer.inference.engines.requirements import BundleMember, PinnedBundle
from omnia_infer.inference.install.fetch.bundle import BundleFetcher
from omnia_infer.inference.install.fetch.pinned import FetchError, PinnedFetch

WORKER = b"\x7fELF the native worker"
WHEEL = b"PK a wheel"
KIT = PinnedBundle("1.1.0", "https://example.org/v1.1.0/omnia-infer-1.1.0-linux-x86_64.zip")


def member(path: str = "bin/gateway-worker", data: bytes = WORKER) -> BundleMember:
    return BundleMember(KIT, path, hashlib.sha256(data).hexdigest(), len(data))


def kit(files: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for path, data in files.items():
            archive.writestr(path, data)
    return out.getvalue()


FULL_KIT = kit({"bin/gateway-worker": WORKER, "wheels/omnia_x-1.1.0-py3-none-any.whl": WHEEL,
                "bundle.json": b"{}"})


class Transport:
    def __init__(self, body: bytes = FULL_KIT, status: int = 200) -> None:
        self.body, self.status, self.urls = body, status, []

    @contextlib.contextmanager
    def stream(self, url: str, *, start: int = 0):
        self.urls.append(url)
        yield self.status, iter([self.body])


def fetcher(tmp_path, transport=None, artifacts=None) -> BundleFetcher:
    return BundleFetcher(tmp_path / "bin", PinnedFetch(transport or Transport()), artifacts)


@pytest.fixture(autouse=True)
def _no_artifacts_dir(monkeypatch):
    monkeypatch.delenv(BundleFetcher.ARTIFACTS_ENV, raising=False)


def test_the_kit_is_fetched_once_and_each_member_extracted_and_verified(tmp_path):
    transport = Transport()
    worker = fetcher(tmp_path, transport).member(member())
    wheel = fetcher(tmp_path, transport).member(
        member("wheels/omnia_x-1.1.0-py3-none-any.whl", WHEEL))

    folder = tmp_path / "bin" / "native" / "1.1.0"
    assert (worker, worker.read_bytes()) == (folder / "bin/gateway-worker", WORKER)
    assert wheel.read_bytes() == WHEEL
    assert transport.urls == [KIT.url]
    assert (folder / KIT.name).is_file(), "the kit is kept for the next member"


def test_a_member_already_extracted_is_not_fetched_again(tmp_path):
    fetcher(tmp_path).member(member())
    (tmp_path / "bin" / "native" / "1.1.0" / KIT.name).unlink()
    transport = Transport(status=500)

    assert fetcher(tmp_path, transport).member(member()).read_bytes() == WORKER
    assert transport.urls == []


def test_a_member_that_is_not_the_pinned_file_is_refused_and_the_kit_dropped(tmp_path):
    transport = Transport(kit({"bin/gateway-worker": b"\x7fELF another worker build"}))

    with pytest.raises(FetchError, match="is not the pinned file"):
        fetcher(tmp_path, transport).member(member())
    folder = tmp_path / "bin" / "native" / "1.1.0"
    assert not (folder / "bin/gateway-worker").exists()
    assert not (folder / KIT.name).exists(), "the next attempt downloads the kit afresh"


def test_a_kit_without_the_member_says_so(tmp_path):
    with pytest.raises(FetchError, match="holds no bin/missing"):
        fetcher(tmp_path).member(member("bin/missing"))


def test_a_file_that_is_no_zip_is_refused(tmp_path):
    with pytest.raises(FetchError, match="cannot be read as a zip"):
        fetcher(tmp_path, Transport(b"<html>not found</html>")).member(member())


def test_a_failed_download_names_the_kit_and_the_offline_folder(tmp_path):
    with pytest.raises(FetchError) as refused:
        fetcher(tmp_path, Transport(status=404)).member(member())
    assert KIT.name in str(refused.value) and BundleFetcher.ARTIFACTS_ENV in str(refused.value)
    assert not (tmp_path / "bin" / "native" / "1.1.0" / KIT.name).exists()


def test_offline_the_kit_in_the_artifacts_folder_is_used_in_place(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / KIT.name).write_bytes(FULL_KIT)
    transport = Transport(status=500)

    path = fetcher(tmp_path, transport, artifacts).member(member())

    assert path.read_bytes() == WORKER and transport.urls == []
    assert not (tmp_path / "bin" / "native" / "1.1.0" / KIT.name).exists()


def test_offline_a_loose_member_is_taken_and_a_wrong_one_refused(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "gateway-worker").write_bytes(WORKER)
    assert fetcher(tmp_path, Transport(status=500), artifacts).member(member()).read_bytes() \
        == WORKER

    (artifacts / "gateway-worker").write_bytes(b"not it")
    shutil.rmtree(tmp_path / "bin")
    with pytest.raises(FetchError, match="is not the pinned gateway-worker"):
        fetcher(tmp_path, Transport(status=500), artifacts).member(member())


def test_the_offline_folder_comes_from_its_environment_variable(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / KIT.name).write_bytes(FULL_KIT)
    monkeypatch.setenv(BundleFetcher.ARTIFACTS_ENV, str(artifacts))

    assert BundleFetcher(tmp_path / "bin", PinnedFetch(Transport(status=500))).member(
        member()).read_bytes() == WORKER


def test_the_kit_is_read_with_zipfile_never_a_zip_tool(tmp_path, monkeypatch):
    def no_process(*args, **kwargs):
        raise AssertionError(f"a process was started: {args}")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None)  # no unzip, no tar

    assert fetcher(tmp_path).member(member()).read_bytes() == WORKER
