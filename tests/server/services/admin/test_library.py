"""``ModelLibraryService.prepare``: runs only ``EnsureEngineStep`` (an ``EngineInstaller``),
never a fetcher; on an unprepared model, ``PUT /admin/selection``-style refusal happens before
``SelectionService`` reaches a fetcher either (covered in ``test_selection_service.py``).

A model's env IS its engine's for a mode: preparing, updating or removing it does so for every
model on that engine (every Whisper size on faster_whisper)."""

from __future__ import annotations

import pytest

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.devices.machine import Environment, MemoryModel, Platform
from omnia_infer.inference.catalog import ModelCatalog
from omnia_infer.inference.catalog.models import ModeFit, ModelSpec, ModelVariant
from omnia_infer.inference.catalog.offer import AvailabilityResolver, BackendResolver, ModelOffer
from omnia_infer.inference.install.fetch.pinned import PinnedFetch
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


def _service(tmp_path, engine_installer, model_installer=None, catalog=None, models_root=None):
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

    home = HomeLayout(tmp_path, models_root)
    model_manager = ModelManager({})
    engine_service = EngineService(install_record, EngineUninstaller(), home.engines_dir,
                                   model_manager)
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


async def test_prepare_lists_the_model_prepared_in_that_mode(tmp_path):
    installer = FakeEngineInstaller()
    service = _service(tmp_path, installer)
    job = service.prepare("m", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))
    assert service.model("m", _env()).modes["cpu"].env == "prepared"


def _whisper(model_id, size_label):
    return ModelSpec(id=model_id, kind=Kind.STT, name=model_id, licence="MIT",
                     family="Whisper", size_label=size_label,
                     variants=(ModelVariant("faster_whisper", (Mode.CPU,),
                                            fit={Mode.CPU: ModeFit(1)}),))


_WHISPERS = ("whisper-small", "whisper-large-v3")


def _whisper_service(tmp_path):
    catalog = ModelCatalog([_whisper("whisper-small", "small"),
                            _whisper("whisper-large-v3", "large-v3")])
    return _service(tmp_path, FakeEngineInstaller(), catalog=catalog)


def _env_states(service):
    return {model_id: service.model(model_id, _env()).modes["cpu"].env for model_id in _WHISPERS}


async def test_preparing_one_whisper_size_prepares_every_size(tmp_path):
    service = _whisper_service(tmp_path)
    assert set(_env_states(service).values()) == {"not_prepared"}

    job = service.prepare("whisper-small", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))

    assert _env_states(service) == {"whisper-small": "prepared",
                                    "whisper-large-v3": "prepared"}
    assert {m.id for m in service.list(_env(), prepared=True).models} == set(_WHISPERS)


async def test_removing_the_env_unprepares_every_size_and_stops_a_served_sibling(tmp_path):
    from omnia_infer.inference.serving.replicas.pool import WorkerPool

    service = _whisper_service(tmp_path)
    job = service.prepare("whisper-small", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))
    (service.home.engine_dir("faster_whisper") / "env").mkdir(parents=True)
    service.model_manager.register("whisper-small", "stt", WorkerPool(
        "whisper-small", 0, None, launch_factory=lambda port, device: None), "cpu", False,
        "faster_whisper")

    job = service.remove("whisper-large-v3", _env(), mode="cpu", part="env")
    await until(lambda: job.state in ("done", "failed"))

    assert job.state == "done"
    assert set(_env_states(service).values()) == {"not_prepared"}
    assert service.model_manager.model_ids_of("stt") == []
    assert not service.home.engine_dir("faster_whisper").exists()


def test_a_lock_mismatch_offers_an_update_for_every_size(tmp_path):
    service = _whisper_service(tmp_path)
    service.engine_installation.install_record.mark_installed(
        "faster_whisper", "cpu", "a-lock-an-older-version-installed", "0.7.4")

    assert set(_env_states(service).values()) == {"update_available"}


def test_an_adopted_operator_env_is_prepared_for_every_size(tmp_path):
    service = _whisper_service(tmp_path)
    service.engine_installation.install_record.adopt("faster_whisper", ("cpu",), "0.7.5")

    assert set(_env_states(service).values()) == {"prepared"}


async def test_a_sibling_size_is_accepted_on_pick_after_preparing_another(tmp_path):
    from omnia_infer.client.schemas.admin.selection import ModelChoice, SelectionUpdate
    from omnia_infer.core.home import SelectionStore
    from omnia_infer.inference.serving import ConfigSwap
    from omnia_infer.server.services.admin.selection import SelectionService
    from omnia_infer.server.services.pool_factory import WorkerPoolFactory

    service = _whisper_service(tmp_path)
    job = service.prepare("whisper-small", ["cpu"], _env())
    await until(lambda: job.state in ("done", "failed"))
    service.model_library.mark_weights(
        "whisper-large-v3", present=True, weights_mib=1,
        weights_dir=service.home.model_dir("stt", "whisper-large-v3"))
    selection = SelectionService(
        service.catalog_lookup.catalog, service.catalog_lookup.model_offer,
        service.model_library, service.home, service.model_manager, ConfigSwap(),
        SelectionStore(service.home.config_file),
        # A pick always runs its fetch step; these sizes pin no files, so nothing is fetched.
        model_installer=ModelInstaller(fetch=PinnedFetch()),
        worker_pool_factory=WorkerPoolFactory(
            service.home, service.engine_installation.install_record, _env()),
        job_board=service.job_board, engine_service=service.engine_service)

    job = selection.update(SelectionUpdate(stt=(ModelChoice("whisper-large-v3", "cpu"),),
                                           load=False), _env())
    await until(lambda: job.state in ("done", "failed"))

    assert job.state == "done"
    assert service.model_manager.model_ids_of("stt") == ["whisper-large-v3"]


@pytest.mark.parametrize("models_root", [None, "elsewhere/weights"])
async def test_fetch_runs_through_the_model_installer_every_container_actually_wires(
        tmp_path, models_root):
    """``EngineInstallation.model_installer`` is a required field, not an assert-guarded
    optional: a real fetch reaches the weights through it, end to end — into the home's own
    ``models/``, or the ``--models-dir`` one when one is set."""
    from omnia_infer.inference.catalog.models import PinnedAsset

    model = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                      variants=(ModelVariant(
                          "llamacpp", (Mode.CPU,),
                          assets=(PinnedAsset("http://x/w.gguf", 4, "deadbeef", "w.gguf"),),
                          fit={Mode.CPU: ModeFit(1)}),))
    fetched = []

    class FakeFetch:
        def fetch(self, asset, dest, progress, cancelled=None):
            fetched.append(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"x" * asset.size)
            return dest

    installer = FakeEngineInstaller()
    model_installer = ModelInstaller(engine_installer=installer, fetch=FakeFetch())
    weights = tmp_path / models_root if models_root else None
    service = _service(tmp_path, installer, model_installer, models_root=weights)
    # Patch the catalog to carry this test's own pinned asset.
    lookup = service.catalog_lookup
    service.catalog_lookup = CatalogLookup(ModelCatalog([model]), lookup.model_offer,
                                           lookup.availability)
    job = service.fetch("m", "cpu", _env())
    await until(lambda: job.state in ("done", "failed"))
    assert job.state == "done"
    assert [dest.name for dest in fetched] == ["w.gguf"]
    assert fetched[0].is_relative_to(weights or tmp_path / "models")
    assert service.model_library.entry("m").weights_present


def _served(service, model_id, on_gpu):
    from omnia_infer.inference.serving.replicas.pool import WorkerPool

    service.model_manager.register(model_id, "stt", WorkerPool(
        model_id, 0, None, launch_factory=lambda port, device: None), "cpu", on_gpu,
        "faster_whisper")


async def test_removing_the_weights_stops_the_model_whatever_mode_it_is_served_in(tmp_path):
    service = _whisper_service(tmp_path)
    _served(service, "whisper-small", on_gpu=True)

    job = service.remove("whisper-small", _env(), part="weights")
    await until(lambda: job.state in ("done", "failed"))

    assert job.state == "done"
    assert service.model_manager.model_ids_of("stt") == []


async def test_removing_all_for_the_cpu_stops_a_model_served_on_the_gpu(tmp_path):
    """Its weights go, and they serve every mode: the GPU pool must not outlive them."""
    service = _whisper_service(tmp_path)
    _served(service, "whisper-small", on_gpu=True)

    job = service.remove("whisper-small", _env(), mode="cpu", part="all")
    await until(lambda: job.state in ("done", "failed"))

    assert job.state == "done"
    assert service.model_manager.model_ids_of("stt") == []


def test_weights_fetched_under_another_models_dir_are_absent_here(tmp_path):
    service = _whisper_service(tmp_path)
    service.model_library.mark_weights(
        "whisper-small", present=True, weights_mib=480,
        weights_dir=tmp_path / "old-weights" / "stt" / "whisper-small")

    assert service.model("whisper-small", _env()).modes["cpu"].weights == "absent"

    service.model_library.mark_weights(
        "whisper-small", present=True, weights_mib=480,
        weights_dir=service.home.model_dir("stt", "whisper-small"))
    assert service.model("whisper-small", _env()).modes["cpu"].weights == "present"
