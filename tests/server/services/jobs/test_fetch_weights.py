"""``FetchWeightsStep``: skips the installer entirely once ``ModelLibrary.is_present`` says the
model's pinned assets are already on disk — a pick with weights already there downloads
nothing, even through a moved ``--models-dir`` (§2.6, D7)."""

from __future__ import annotations

from omnia_infer.inference.catalog.models import ModelVariant, PinnedAsset
from omnia_infer.inference.install.state.models import ModelLibrary
from omnia_infer.server.services.jobs.board import CancelToken, MonotonicProgress
from omnia_infer.server.services.jobs.fetch_weights import FetchWeightsStep


class _PoisonInstaller:
    def fetch(self, *args, **kwargs):
        raise AssertionError("no fetch needed: weights already present on disk")


def _variant(*assets: PinnedAsset) -> ModelVariant:
    return ModelVariant("llamacpp", (), assets=assets)


async def test_a_pick_with_files_already_present_downloads_nothing(tmp_path):
    asset = PinnedAsset("http://example/m.gguf", 10, "deadbeef")
    dest = tmp_path / "new" / "m"
    dest.mkdir(parents=True)
    (dest / "m.gguf").write_bytes(b"0" * 10)
    library = ModelLibrary(tmp_path / "library.json")
    # The record still names an old folder (a moved --models-dir): is_present must look at the
    # new one's own files, never trust the stale record to skip them for the wrong reason.
    library.mark_weights("m", present=True, weights_mib=0, weights_dir=tmp_path / "old" / "m")
    step = FetchWeightsStep("m", "cpu", _variant(asset), dest, _PoisonInstaller(), library)

    await step.run(MonotonicProgress(), CancelToken())

    assert library.entry("m").weights_dir == str(dest)
