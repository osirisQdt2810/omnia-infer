"""``ModelLibraryService.prepare``: runs only ``EnsureEngineStep`` (an ``EngineInstaller``),
never a fetcher; on an unprepared model, ``PUT /admin/selection``-style refusal happens before
``SelectionService`` reaches a fetcher either (covered in ``test_selection_service.py``)."""

from __future__ import annotations

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.devices.machine import Environment, MemoryModel, Platform
from omnia_infer.inference.catalog import ModelCatalog
from omnia_infer.inference.catalog.models import ModeFit, ModelSpec, ModelVariant
from omnia_infer.inference.catalog.offer import AvailabilityResolver, BackendResolver, ModelOffer
from omnia_infer.inference.install.model import ModelInstaller
from omnia_infer.inference.install.state.engines import InstallRecord
from omnia_infer.inference.install.state.models import ModelLibrary
from omnia_infer.server.services.admin.library import (
    CatalogLookup,
    EngineInstallation,
    ModelLibraryService,
)
from omnia_infer.server.services.jobs import JobBoard
from tests.helpers import until


class FakeEngineInstaller:
    def __init__(self):
        self.calls = []

    def install(self, engine_name, plan, env, *, progress, cancelled):
        self.calls.append((engine_name, plan))
        progress(1, 1)


def _catalog():
    model = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                      variants=(ModelVariant("llamacpp", (Mode.CPU,),
                                             fit={Mode.CPU: ModeFit(1)}),))
    return ModelCatalog([model])


def _service(tmp_path, engine_installer, model_installer=None, catalog=None):
    catalog = catalog or _catalog()
    resolver = BackendResolver()
    model_offer = ModelOffer(resolver)
    availability = AvailabilityResolver(resolver)
    install_record = InstallRecord(tmp_path / "installed.json")
    model_library = ModelLibrary(tmp_path / "library.json")
    from omnia_infer.core.home import HomeLayout
    from omnia_infer.inference.install import EngineUninstaller
    from omnia_infer.inference.serving import ModelManager
    from omnia_infer.server.services.admin.engines import EngineService

    home = HomeLayout(tmp_path)
    model_manager = ModelManager({})
    engine_service = EngineService(install_record, model_library, EngineUninstaller(),
                                   home.engines_dir, model_manager)
    job_board = JobBoard()
    catalog_lookup = CatalogLookup(catalog, model_offer, availability)
    engine_installation = EngineInstallation(engine_installer, install_record,
                                             model_installer or ModelInstaller(), "0.6.0")
    return ModelLibraryService(catalog_lookup, engine_installation, model_library, home,
                               job_board, engine_service, model_manager)


def _env():
    return Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 32768))


def test_list_carries_each_models_family_and_size(tmp_path):
    def spec(model_id, size_label):
        return ModelSpec(id=model_id, kind=Kind.STT, name=model_id, licence="MIT",
                         family="Whisper", size_label=size_label,
                         variants=(ModelVariant("faster_whisper", (Mode.CPU,),
                                                fit={Mode.CPU: ModeFit(1)}),))

    catalog = ModelCatalog([spec("whisper-tiny", "tiny"), spec("whisper-base", "base")])
    listing = _service(tmp_path, FakeEngineInstaller(), catalog=catalog).list(
        _env(), show_all=True)
    assert [(m.family, m.size_label) for m in listing.models] == [("Whisper", "tiny"),
                                                                  ("Whisper", "base")]


async def test_prepare_runs_ensure_engine_step_only_never_a_fetcher(tmp_path):
    installer = FakeEngineInstaller()
    service = _service(tmp_path, installer)
    job = service.prepare("m", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))
    assert job.state == "done"
    assert installer.calls and installer.calls[0][0] == "llamacpp"


async def test_prepare_marks_the_model_prepared_in_that_mode(tmp_path):
    installer = FakeEngineInstaller()
    service = _service(tmp_path, installer)
    job = service.prepare("m", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))
    entry = service.model_library.entry("m")
    assert "cpu" in entry.prepared_modes


async def test_fetch_runs_through_the_model_installer_every_container_actually_wires(tmp_path):
    """``EngineInstallation.model_installer`` is a required field, not an assert-guarded
    optional: a real fetch reaches the weights through it, end to end."""
    from omnia_infer.inference.catalog.models import PinnedAsset

    model = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                      variants=(ModelVariant(
                          "llamacpp", (Mode.CPU,),
                          assets=(PinnedAsset("http://x/w.gguf", 4, "deadbeef", "w.gguf"),),
                          fit={Mode.CPU: ModeFit(1)}),))
    fetched = []

    class FakeFetch:
        def fetch(self, asset, dest, progress, cancelled=None):
            fetched.append(asset.name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"x" * asset.size)
            return dest

    installer = FakeEngineInstaller()
    model_installer = ModelInstaller(engine_installer=installer, fetch=FakeFetch())
    service = _service(tmp_path, installer, model_installer)
    # Patch the catalog to carry this test's own pinned asset.
    lookup = service.catalog_lookup
    service.catalog_lookup = CatalogLookup(ModelCatalog([model]), lookup.model_offer,
                                           lookup.availability)
    job = service.fetch("m", "cpu", _env())
    await until(lambda: job.state in ("done", "failed"))
    assert job.state == "done"
    assert fetched == ["w.gguf"]
    assert service.model_library.entry("m").weights_present
