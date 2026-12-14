"""``GoGatewayWorker`` (1.1, D44): this platform's pinned build of this version, fetched once and
verified, read first from the artifacts folder; ``prepare`` raises ``ConfigError`` when it cannot
be had."""

from __future__ import annotations

import contextlib
import hashlib
import os

import pytest

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home import HomeLayout
from omnia_infer.inference.engines.requirements import PinnedArtifact
from omnia_infer.inference.install.fetch.pinned import FetchError, PinnedFetch
from omnia_infer.server.bootstrap.gateway.fleet import GatewayWorkerSpec
from omnia_infer.server.bootstrap.gateway.implementations import GatewayWorker, GoGatewayWorker

BINARY = b"\x7fELF a native gateway worker"
VERSION = "1.1.0"


def artifact(data: bytes = BINARY, version: str = VERSION) -> PinnedArtifact:
    return PinnedArtifact(version, f"https://example.org/v{version}/gateway-worker-{version}-x",
                          hashlib.sha256(data).hexdigest(), len(data))


class Fetcher:
    """Serves one body for any URL, counting the fetches."""

    def __init__(self, data: bytes = BINARY, status: int = 200) -> None:
        self.data, self.status, self.urls = data, status, []

    @contextlib.contextmanager
    def stream(self, url: str, *, start: int = 0):
        self.urls.append(url)
        yield self.status, iter([self.data[start:]])


def go_worker(tmp_path, *, fetcher=None, pins=None, version=VERSION) -> GoGatewayWorker:
    return GoGatewayWorker(HomeLayout(tmp_path / "home"), version,
                           pins if pins is not None else {"linux-x86_64": artifact()},
                           PinnedFetch(fetcher or Fetcher()), platform="linux-x86_64")


@pytest.fixture(autouse=True)
def _no_artifacts_dir(monkeypatch):
    monkeypatch.delenv(GoGatewayWorker.ARTIFACTS_ENV, raising=False)


def test_it_is_a_gateway_worker_named_go(tmp_path):
    worker = go_worker(tmp_path)
    assert isinstance(worker, GatewayWorker) and worker.implementation == "go"


def test_prepare_fetches_the_pinned_binary_once_and_verifies_it(tmp_path):
    fetcher = Fetcher()
    worker = go_worker(tmp_path, fetcher=fetcher)
    worker.prepare()
    path = tmp_path / "home" / "bin" / "gateway-worker" / VERSION / f"gateway-worker-{VERSION}-x"
    assert worker.executable() == [str(path)] and path.read_bytes() == BINARY
    if os.name != "nt":
        assert os.access(path, os.X_OK)
    go_worker(tmp_path, fetcher=fetcher).prepare()
    assert len(fetcher.urls) == 1


def test_its_command_line_is_the_binary_then_the_gateway_command(tmp_path):
    argv = go_worker(tmp_path).command_line(GatewayWorkerSpec("gw-1"), channel="127.0.0.1:1",
                                            control="http://c", admin="http://a",
                                            home=tmp_path, fd=7)
    assert argv[0].endswith(f"gateway-worker-{VERSION}-x")
    assert argv[1:] == ["gateway", "--worker-id", "gw-1", "--channel", "127.0.0.1:1",
                        "--control", "http://c", "--admin", "http://a", "--home", str(tmp_path),
                        "--listen-fd", "7"]


def test_a_binary_that_is_not_the_pinned_one_is_refused(tmp_path):
    worker = go_worker(tmp_path, fetcher=Fetcher(b"\x7fELF another build, same size!"[
        :len(BINARY)]))
    with pytest.raises(ConfigError, match="could not be fetched"):
        worker.prepare()


def test_offline_the_artifacts_folder_is_read_first(tmp_path, monkeypatch):
    folder = tmp_path / "artifacts"
    folder.mkdir()
    (folder / f"gateway-worker-{VERSION}-x").write_bytes(BINARY)
    monkeypatch.setenv(GoGatewayWorker.ARTIFACTS_ENV, str(folder))
    fetcher = Fetcher(status=500)
    assert go_worker(tmp_path, fetcher=fetcher).ensure().read_bytes() == BINARY
    assert fetcher.urls == []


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


def test_a_platform_with_no_build_cannot_be_had(tmp_path):
    with pytest.raises(ConfigError, match="no native gateway worker is built for linux-x86_64"):
        go_worker(tmp_path, pins={"macos-arm64": artifact()}).prepare()


def test_a_build_of_another_version_is_never_used(tmp_path):
    with pytest.raises(ConfigError, match="pinned at 1.0.0, this omnia-infer is 1.1.0"):
        go_worker(tmp_path, pins={"linux-x86_64": artifact(version="1.0.0")}).ensure()


def test_an_upgrade_fetches_the_new_version_into_its_own_folder(tmp_path):
    new = artifact(b"\x7fELF the next worker", "1.2.0")
    path = go_worker(tmp_path, pins={"linux-x86_64": new}, version="1.2.0",
                     fetcher=Fetcher(b"\x7fELF the next worker")).ensure()
    assert path.parent.name == "1.2.0"


def test_the_platform_key_is_the_manifests_spelling():
    os_name, _, arch = GoGatewayWorker.platform_key().partition("-")
    assert os_name in ("macos", "linux", "windows") and arch in ("arm64", "x86_64")


def test_the_generated_pins_name_only_this_releases_builds():
    from omnia_infer.inference.engines.pins import GATEWAY_WORKER

    assert {pinned.version for pinned in GATEWAY_WORKER.values()} <= {VERSION}
    assert all(pinned.url.startswith("https://github.com/") for pinned in
               GATEWAY_WORKER.values())


def test_a_fetch_error_is_a_config_error(tmp_path):
    class Broken:
        def fetch(self, *args, **kwargs):
            raise FetchError("no route to host")

    worker = GoGatewayWorker(HomeLayout(tmp_path), VERSION, {"linux-x86_64": artifact()},
                             Broken(), platform="linux-x86_64")
    with pytest.raises(ConfigError, match="no route to host"):
        worker.prepare()
