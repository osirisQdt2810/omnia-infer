"""``FetchWeightsStep``: always goes through the installer, so a pick with files already present
verifies their sha256 once and downloads nothing, even through a moved ``--models-dir``; a
size-matched corrupt file is fetched again (§2.6, D7)."""

from __future__ import annotations

import contextlib
import hashlib

from omnia_infer.coordinator.admin.jobs.board import CancelToken, MonotonicProgress
from omnia_infer.coordinator.admin.jobs.steps.fetch_weights import FetchWeightsStep
from omnia_infer.library.catalog.models import ModelVariant, PinnedAsset
from omnia_infer.library.install.fetch.pinned import PinnedFetch
from omnia_infer.library.install.model import ModelInstaller
from omnia_infer.library.install.state.models import ModelLibrary

_BODY = b"0123456789"
_ASSET = PinnedAsset("http://example/m.gguf", len(_BODY), hashlib.sha256(_BODY).hexdigest())


class _PoisonFetcher:
    """The transport: touching it means a download, which a verified file never needs."""

    def stream(self, url, *, start=0):
        raise AssertionError("no download needed: the file on disk matches its sha256")


class _ServingFetcher:
    def __init__(self) -> None:
        self.calls: list[int] = []

    @contextlib.contextmanager
    def stream(self, url, *, start=0):
        self.calls.append(start)
        yield 200, iter([_BODY])


def _variant(*assets: PinnedAsset) -> ModelVariant:
    return ModelVariant("llamacpp", (), assets=assets)


async def test_a_pick_with_files_already_present_verifies_and_downloads_nothing(tmp_path):
    dest = tmp_path / "new" / "m"
    dest.mkdir(parents=True)
    (dest / "m.gguf").write_bytes(_BODY)
    library = ModelLibrary(tmp_path / "library.json")
    # The record still names an old folder (a moved --models-dir): the step must verify the new
    # one's own files, then point the record at them.
    library.mark_weights("m", present=True, weights_mib=0, weights_dir=tmp_path / "old" / "m")
    installer = ModelInstaller(fetch=PinnedFetch(_PoisonFetcher()))
    step = FetchWeightsStep("m", "cpu", _variant(_ASSET), dest, installer, library)

    await step.run(MonotonicProgress(), CancelToken())

    assert (dest / "m.gguf").read_bytes() == _BODY
    assert library.entry("m").weights_dir == str(dest)


async def test_a_size_matched_corrupt_file_is_fetched_again(tmp_path):
    dest = tmp_path / "m"
    dest.mkdir()
    (dest / "m.gguf").write_bytes(b"x" * len(_BODY))  # the pinned size, the wrong bytes
    library = ModelLibrary(tmp_path / "library.json")
    fetcher = _ServingFetcher()
    installer = ModelInstaller(fetch=PinnedFetch(fetcher))
    step = FetchWeightsStep("m", "cpu", _variant(_ASSET), dest, installer, library)

    await step.run(MonotonicProgress(), CancelToken())

    assert fetcher.calls == [0]
    assert (dest / "m.gguf").read_bytes() == _BODY
    assert library.entry("m").present_in(dest)
