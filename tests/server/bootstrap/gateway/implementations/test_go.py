"""``GoGatewayWorker`` (1.1, D44): this platform's pinned build of this version, a member of its
release kit, fetched once and verified, read first from the artifacts folder; ``prepare`` raises
``ConfigError`` when it cannot be had, which the selector turns into the Python workers."""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import zipfile

import pytest

from omnia_infer import __version__
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home import HomeLayout
from omnia_infer.inference.engines.requirements import BundleMember, PinnedBundle
from omnia_infer.inference.install.fetch.pinned import FetchError, PinnedFetch
from omnia_infer.server.bootstrap.gateway.fleet import GatewayWorkerSpec
from omnia_infer.server.bootstrap.gateway.implementations import GatewayWorker, GoGatewayWorker

BINARY = b"\x7fELF a native gateway worker"
#: This release: the generated pins must name its kits (the rows move with every release).
VERSION = __version__
PATH = f"bin/gateway-worker-{VERSION}-x"


def member(data: bytes = BINARY, version: str = VERSION) -> BundleMember:
    kit = PinnedBundle(version, f"https://example.org/v{version}/omnia-infer-{version}-x.zip")
    return BundleMember(kit, f"bin/gateway-worker-{version}-x",
                        hashlib.sha256(data).hexdigest(), len(data))


def kit(data: bytes = BINARY, path: str = PATH) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr(path, data)
    return out.getvalue()


class Fetcher:
    """Serves one body for any URL, counting the fetches."""

    def __init__(self, data: bytes = b"", status: int = 200) -> None:
        self.data, self.status, self.urls = data or kit(), status, []

    @contextlib.contextmanager
    def stream(self, url: str, *, start: int = 0):
        self.urls.append(url)
        yield self.status, iter([self.data[start:]])


def go_worker(tmp_path, *, fetcher=None, pins=None, version=VERSION) -> GoGatewayWorker:
    return GoGatewayWorker(HomeLayout(tmp_path / "home"), version,
                           pins if pins is not None else {"linux-x86_64": member()},
                           PinnedFetch(fetcher or Fetcher()), platform="linux-x86_64")


@pytest.fixture(autouse=True)
def _no_artifacts_dir(monkeypatch):
    monkeypatch.delenv(GoGatewayWorker.ARTIFACTS_ENV, raising=False)


def test_it_is_a_gateway_worker_named_go(tmp_path):
    worker = go_worker(tmp_path)
    assert isinstance(worker, GatewayWorker) and worker.implementation == "go"


def test_prepare_takes_the_binary_from_its_kit_once_and_verifies_it(tmp_path):
    fetcher = Fetcher()
    worker = go_worker(tmp_path, fetcher=fetcher)
    worker.prepare()
    path = tmp_path / "home" / "bin" / "native" / VERSION / PATH
    assert worker.executable() == [str(path)] and path.read_bytes() == BINARY
    if os.name != "nt":
        assert os.access(path, os.X_OK)
    go_worker(tmp_path, fetcher=fetcher).prepare()
    assert fetcher.urls == [f"https://example.org/v{VERSION}/omnia-infer-{VERSION}-x.zip"]


def test_its_command_line_is_the_binary_then_the_gateway_command(tmp_path):
    argv = go_worker(tmp_path).command_line(GatewayWorkerSpec("gw-1"), channel="127.0.0.1:1",
                                            control="http://c", admin="http://a",
                                            home=tmp_path, fd=7)
    assert argv[0].endswith(f"gateway-worker-{VERSION}-x")
    assert argv[1:] == ["gateway", "--worker-id", "gw-1", "--channel", "127.0.0.1:1",
                        "--control", "http://c", "--admin", "http://a", "--home", str(tmp_path),
                        "--listen-fd", "7"]


def test_a_binary_that_is_not_the_pinned_one_is_refused(tmp_path):
    other = b"\x7fELF another build, same size!"[:len(BINARY)]
    worker = go_worker(tmp_path, fetcher=Fetcher(kit(other)))
    with pytest.raises(ConfigError, match="is not the pinned file"):
        worker.prepare()


def test_offline_the_kit_in_the_artifacts_folder_is_read_first(tmp_path, monkeypatch):
    folder = tmp_path / "artifacts"
    folder.mkdir()
    (folder / f"omnia-infer-{VERSION}-x.zip").write_bytes(kit())
    monkeypatch.setenv(GoGatewayWorker.ARTIFACTS_ENV, str(folder))
    fetcher = Fetcher(status=500)
    assert go_worker(tmp_path, fetcher=fetcher).ensure().read_bytes() == BINARY
    assert fetcher.urls == []


def test_offline_the_binary_alone_is_taken_too(tmp_path, monkeypatch):
    folder = tmp_path / "artifacts"
    folder.mkdir()
    (folder / f"gateway-worker-{VERSION}-x").write_bytes(BINARY)
    monkeypatch.setenv(GoGatewayWorker.ARTIFACTS_ENV, str(folder))
    assert go_worker(tmp_path, fetcher=Fetcher(status=500)).ensure().read_bytes() == BINARY


def test_a_wrong_file_in_the_artifacts_folder_is_refused(tmp_path, monkeypatch):
    folder = tmp_path / "artifacts"
    folder.mkdir()
    (folder / f"gateway-worker-{VERSION}-x").write_bytes(b"not it")
    monkeypatch.setenv(GoGatewayWorker.ARTIFACTS_ENV, str(folder))
    with pytest.raises(ConfigError, match="is not the pinned"):
        go_worker(tmp_path).ensure()


def test_offline_with_nothing_names_the_url_and_the_folder_option(tmp_path):
    with pytest.raises(ConfigError) as refused:
        go_worker(tmp_path, fetcher=Fetcher(status=404)).ensure()
    assert "https://example.org/" in str(refused.value)
    assert GoGatewayWorker.ARTIFACTS_ENV in str(refused.value)
    assert f"omnia-infer-{VERSION}-x.zip" in str(refused.value)


@pytest.mark.parametrize("platform", ["linux-arm64", "macos-x86_64", "windows-arm64"])
def test_a_platform_with_no_kit_cannot_be_had_so_the_python_workers_run(tmp_path, platform):
    worker = GoGatewayWorker(HomeLayout(tmp_path), VERSION, platform=platform)
    with pytest.raises(ConfigError, match=f"no native gateway worker is built for {platform}"):
        worker.prepare()


def test_a_build_of_another_version_is_never_used(tmp_path):
    with pytest.raises(ConfigError, match=f"pinned at 1.0.0, this omnia-infer is {VERSION}"):
        go_worker(tmp_path, pins={"linux-x86_64": member(version="1.0.0")}).ensure()


def test_an_upgrade_fetches_the_new_version_into_its_own_folder(tmp_path):
    new = member(b"\x7fELF the next worker", "1.2.0")
    path = go_worker(tmp_path, pins={"linux-x86_64": new}, version="1.2.0",
                     fetcher=Fetcher(kit(b"\x7fELF the next worker", new.path))).ensure()
    assert path.parent.parent.name == "1.2.0"


def test_the_platform_key_is_the_manifests_spelling():
    os_name, _, arch = GoGatewayWorker.platform_key().partition("-")
    assert os_name in ("macos", "linux", "windows") and arch in ("arm64", "x86_64")


def test_the_generated_pins_name_only_this_releases_kits():
    from omnia_infer.inference.engines.pins import GATEWAY_WORKER

    assert {pinned.version for pinned in GATEWAY_WORKER.values()} <= {VERSION}
    assert all(pinned.bundle.url.startswith("https://github.com/") and
               pinned.bundle.name == f"omnia-infer-{VERSION}-{platform}.zip"
               for platform, pinned in GATEWAY_WORKER.items())


def test_a_fetch_error_is_a_config_error(tmp_path):
    class Broken:
        def download(self, *args, **kwargs):
            raise FetchError("no route to host")

    worker = GoGatewayWorker(HomeLayout(tmp_path), VERSION, {"linux-x86_64": member()},
                             Broken(), platform="linux-x86_64")
    with pytest.raises(ConfigError, match="no route to host"):
        worker.prepare()
