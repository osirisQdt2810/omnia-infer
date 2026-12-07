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
    from omnia_infer_client.schemas.common import Mode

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
