"""``ModelInstaller.prepare`` never touches a fetcher; ``.fetch`` never touches an installer."""

from __future__ import annotations

import pytest

from omnia_infer.inference.install.model import ModelInstaller


class PoisonFetch:
    """Raises the moment it is touched — proves ``prepare()`` never reaches a fetcher."""

    def fetch(self, *args, **kwargs):
        raise AssertionError("prepare() must never call PinnedFetch")


class PoisonEngineInstaller:
    """Raises the moment it is touched — proves ``fetch()`` never reaches an installer."""

    def install(self, *args, **kwargs):
        raise AssertionError("fetch() must never call EngineInstaller")


class FakeEngineInstaller:
    def __init__(self):
        self.calls = []

    def install(self, engine_name, plan, env, *, progress, cancelled):
        self.calls.append((engine_name, plan))
        return "an-engine-env"


def test_prepare_never_touches_a_fetcher():
    installer = ModelInstaller(engine_installer=FakeEngineInstaller(), fetch=PoisonFetch())
    result = installer.prepare("llamacpp", plan=object(), env=object())
    assert result == "an-engine-env"


def test_fetch_never_touches_an_engine_installer(tmp_path):
    from omnia_infer.client.schemas.values import Mode
    from omnia_infer.inference.catalog.models import ModeFit, ModelVariant

    fetched = []

    class FakeFetch:
        def fetch(self, asset, dest, progress, cancelled=None):
            fetched.append(asset.name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"x" * asset.size)
            return dest

    from omnia_infer.inference.catalog.models import PinnedAsset

    variant = ModelVariant("piper", (Mode.CPU,),
                          assets=(PinnedAsset("http://x/a.onnx", 4, "deadbeef", "a.onnx"),),
                          fit={Mode.CPU: ModeFit(1)})
    installer = ModelInstaller(engine_installer=PoisonEngineInstaller(), fetch=FakeFetch())
    installer.fetch(variant, Mode.CPU, tmp_path)
    assert fetched == ["a.onnx"]


def test_prepare_without_an_installer_raises_a_clear_error():
    installer = ModelInstaller()
    with pytest.raises(AssertionError, match="needs an EngineInstaller"):
        installer.prepare("llamacpp", plan=object(), env=object())


def test_fetching_several_files_reports_one_bar_over_all_of_them(tmp_path):
    """The smoke test's 0%-then-100% weights bar: the first file finishing is its share of the
    whole, by bytes, and the bar never goes back."""
    from omnia_infer.client.schemas.values import Mode
    from omnia_infer.inference.catalog.models import ModeFit, ModelVariant, PinnedAsset

    class ChunkedFetch:
        def fetch(self, asset, dest, progress, cancelled=None):
            for done in range(0, asset.size + 1, asset.size // 4):
                progress(done, asset.size)
            return dest

    variant = ModelVariant("kokoro", (Mode.CPU,), assets=(
        PinnedAsset("http://x/config.json", 1_000, "0" * 64, "config.json"),
        PinnedAsset("http://x/model.pth", 99_000, "1" * 64, "model.pth")),
        fit={Mode.CPU: ModeFit(1)})
    seen = []
    ModelInstaller(fetch=ChunkedFetch()).fetch(
        variant, Mode.CPU, tmp_path, progress=lambda done, total: seen.append(done / total))

    assert seen == sorted(seen)
    assert max(f for f in seen if f <= 0.011) == 0.01, "the small file is 1% of the bar"
    assert seen[-1] == 1.0
    assert len(set(seen)) >= 8


def test_fetch_asks_disk_room_only_for_the_files_not_already_there(tmp_path):
    """A file already at its pinned size is verified in place, not downloaded again: the room
    asked for is what is still missing, never the whole model again."""
    from omnia_infer.client.schemas.values import Mode
    from omnia_infer.inference.catalog.models import ModeFit, ModelVariant, PinnedAsset

    class RecordingDiskSpace:
        def __init__(self):
            self.required = []

        def require(self, root, needed):
            self.required.append(needed)

    class NoOpFetch:
        def fetch(self, asset, dest, progress, cancelled=None):
            return dest

    (tmp_path / "a.bin").write_bytes(b"a" * 4)  # present, at its pinned size
    (tmp_path / "b.bin").write_bytes(b"b" * 3)  # short: still to fetch
    variant = ModelVariant("piper", (Mode.CPU,), assets=(
        PinnedAsset("http://x/a.bin", 4, "0" * 64, "a.bin"),
        PinnedAsset("http://x/b.bin", 6, "1" * 64, "b.bin"),
        PinnedAsset("http://x/c.bin", 8, "2" * 64, "c.bin")),
        fit={Mode.CPU: ModeFit(1)})
    disk_space = RecordingDiskSpace()

    ModelInstaller(fetch=NoOpFetch(), disk_space=disk_space).fetch(variant, Mode.CPU, tmp_path)

    assert disk_space.required == [6 + 8]
