"""``SelectionService.update``: refused at once (``model_not_prepared``/``model_not_offered``)
with nothing changed, never touching a fetcher or ``EngineInstaller`` in that case."""

from __future__ import annotations

import hashlib

import pytest

from omnia_infer.client.schemas.admin.selection import ModelChoice, SelectionUpdate
from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.core.home import HomeLayout, SelectionStore
from omnia_infer.devices.machine import Environment, MemoryModel, Platform
from omnia_infer.inference.catalog import ModelCatalog
from omnia_infer.inference.catalog.models import ModeFit, ModelSpec, ModelVariant
from omnia_infer.inference.catalog.offer import BackendResolver, ModelFilter, ModelOffer
from omnia_infer.inference.install.engine import EngineUninstaller
from omnia_infer.inference.install.fetch.pinned import PinnedFetch
from omnia_infer.inference.install.model import ModelInstaller
from omnia_infer.inference.install.state.engines import InstallRecord
from omnia_infer.inference.install.state.models import ModelLibrary
from omnia_infer.inference.serving import ConfigSwap, ModelManager
from omnia_infer.server.services.admin.engines import EngineService
from omnia_infer.server.services.admin.selection import SelectionService
from omnia_infer.server.services.failures import ModelNotOffered, ModelNotPrepared, UnknownModel
from omnia_infer.server.services.jobs import JobBoard
from omnia_infer.server.services.jobs.board import CancelToken, MonotonicProgress
from omnia_infer.server.services.pool_factory import WorkerPoolFactory
from tests.helpers import until


def _catalog():
    text = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                     variants=(ModelVariant("llamacpp", (Mode.CPU,),
                                            fit={Mode.CPU: ModeFit(1)}),))
    stt = ModelSpec(id="s", kind=Kind.STT, name="s", licence="MIT",
                    variants=(ModelVariant("faster_whisper", (Mode.CPU,),
                                          fit={Mode.CPU: ModeFit(1)}),))
    return ModelCatalog([text, stt])


def _worker_pool_factory(tmp_path, env):
    home = HomeLayout(tmp_path)
    return WorkerPoolFactory(home, InstallRecord(tmp_path / "installed.json"), env)


def _engine_service(tmp_path):
    return EngineService(InstallRecord(tmp_path / "installed.json"), EngineUninstaller(),
                         tmp_path / "engines", ModelManager({}))


def _prepare(tmp_path, engine, mode="cpu"):
    """What ``prepare`` leaves on disk: the ENGINE installed for the mode, never the model."""
    InstallRecord(tmp_path / "installed.json").mark_installed(engine, mode, "lock", "0.7.5")


def _service(tmp_path, *, model_filter=None):
    home = HomeLayout(tmp_path)
    resolver = BackendResolver()
    return SelectionService(_catalog(), ModelOffer(resolver), ModelLibrary(tmp_path /
                            "library.json"), home, ModelManager({}), ConfigSwap(),
                            SelectionStore(home.config_file), model_installer=None,
                            worker_pool_factory=_worker_pool_factory(tmp_path, _env()),
                            job_board=JobBoard(), engine_service=_engine_service(tmp_path),
                            model_filter=model_filter)


def _env():
    return Environment(Platform("linux", "x86_64", "cpu"), MemoryModel("discrete", 32768))


async def test_an_unprepared_model_is_refused_with_nothing_changed(tmp_path):
    service = _service(tmp_path)
    with pytest.raises(ModelNotPrepared):
        service.update(SelectionUpdate(text=ModelChoice("m", "cpu")), _env())
    assert service.selection_store.read() == {}


async def test_an_unknown_model_id_is_a_400_not_a_crash(tmp_path):
    """Nothing pinned has ever heard of this id — a usage mistake (``PUT /admin/selection``'s
    and ``PUT /setup``'s own wire shape alike), never an uncaught ``KeyError`` turning into a
    bare 500."""
    service = _service(tmp_path)
    with pytest.raises(UnknownModel) as excinfo:
        service.update(SelectionUpdate(text=ModelChoice("no-such-model", "cpu")), _env())
    assert excinfo.value.status == 400
    assert service.selection_store.read() == {}


async def test_a_filtered_model_is_refused_as_not_offered(tmp_path):
    service = _service(tmp_path, model_filter=ModelFilter("text:nothing-*"))
    with pytest.raises(ModelNotOffered):
        service.update(SelectionUpdate(text=ModelChoice("m", "cpu")), _env())
    assert service.selection_store.read() == {}


async def test_a_prepared_model_with_weights_already_present_updates_with_no_download(
        tmp_path):
    library = ModelLibrary(tmp_path / "library.json")
    _prepare(tmp_path, "llamacpp")
    library.mark_weights("m", present=True, weights_mib=0,
                         weights_dir=HomeLayout(tmp_path).model_dir("text", "m"))
    home = HomeLayout(tmp_path)
    resolver = BackendResolver()
    service = SelectionService(_catalog(), ModelOffer(resolver), library, home,
                               ModelManager({"cpu": _FakeProbe()}), ConfigSwap(),
                               SelectionStore(home.config_file),
                               model_installer=_verifying_installer(),
                               worker_pool_factory=_worker_pool_factory(tmp_path, _env()),
                               job_board=JobBoard(), engine_service=_engine_service(tmp_path))
    job = service.update(SelectionUpdate(text=ModelChoice("m", "cpu"), load=False), _env())
    await until(lambda: job.state in ("done", "failed"))
    assert job.state == "done"
    assert service.selection_store.read()["text"] == {"model": "m", "mode": "cpu"}
    assert "m" in service.model_manager.model_ids_of("text")


def test_current_flags_an_already_selected_model_the_filter_now_excludes(tmp_path):
    """D8: a model chosen before the filter narrowed is still served, but shown filtered —
    never because choosing it is refused now (that is model_not_offered, a different path)."""
    home = HomeLayout(tmp_path)
    home.ensure()
    SelectionStore(home.config_file).write({"text": {"model": "m", "mode": "cpu"}})
    service = SelectionService(_catalog(), ModelOffer(BackendResolver()),
                               ModelLibrary(tmp_path / "library.json"), home, ModelManager({}),
                               ConfigSwap(), SelectionStore(home.config_file),
                               model_installer=None,
                               worker_pool_factory=_worker_pool_factory(tmp_path, _env()),
                               job_board=JobBoard(), engine_service=_engine_service(tmp_path),
                               model_filter=ModelFilter("text:nothing-*"))

    selection = service.current()

    assert selection.text.model == "m" and selection.text.filtered is True


def test_current_does_not_flag_a_model_the_filter_still_offers(tmp_path):
    home = HomeLayout(tmp_path)
    home.ensure()
    SelectionStore(home.config_file).write({"text": {"model": "m", "mode": "cpu"}})
    service = SelectionService(_catalog(), ModelOffer(BackendResolver()),
                               ModelLibrary(tmp_path / "library.json"), home, ModelManager({}),
                               ConfigSwap(), SelectionStore(home.config_file),
                               model_installer=None,
                               worker_pool_factory=_worker_pool_factory(tmp_path, _env()),
                               job_board=JobBoard(), engine_service=_engine_service(tmp_path),
                               model_filter=ModelFilter("text:m"))

    assert service.current().text.filtered is False


async def test_a_second_put_never_writes_back_the_first_puts_stale_table(tmp_path):
    """The real bug this guards: PUT text, then PUT stt, used to write the table each request
    built from a snapshot taken BEFORE the first PUT applied — so the second PUT's table had no
    "text" key yet, and overwrote the first choice with nothing. Both jobs are run for real
    here (the single-consumer JobBoard, ApplySelectionStep building its own table at apply
    time), not asserted on in isolation."""
    library = ModelLibrary(tmp_path / "library.json")
    for model_id, kind, engine in (("m", "text", "llamacpp"), ("s", "stt", "faster_whisper")):
        _prepare(tmp_path, engine)
        library.mark_weights(model_id, present=True, weights_mib=0,
                             weights_dir=HomeLayout(tmp_path).model_dir(kind, model_id))
    home = HomeLayout(tmp_path)
    resolver = BackendResolver()
    job_board = JobBoard()
    service = SelectionService(_catalog(), ModelOffer(resolver), library, home,
                               ModelManager({"cpu": _FakeProbe()}), ConfigSwap(),
                               SelectionStore(home.config_file),
                               model_installer=_verifying_installer(),
                               worker_pool_factory=_worker_pool_factory(tmp_path, _env()),
                               job_board=job_board, engine_service=_engine_service(tmp_path))

    first = service.update(SelectionUpdate(text=ModelChoice("m", "cpu"), load=False), _env())
    second = service.update(SelectionUpdate(stt=(ModelChoice("s", "cpu"),), load=False), _env())
    await until(lambda: first.state == "done" and second.state == "done")

    table = service.selection_store.read()
    assert table["text"] == {"model": "m", "mode": "cpu"}
    assert table["stt"] == [{"model": "s", "mode": "cpu"}]
    assert service.model_manager.model_ids_of("text") == ["m"]
    assert service.model_manager.model_ids_of("stt") == ["s"]


class _PoisonFetcher:
    """The transport: touching it means a download, which a verified file never needs."""

    def stream(self, url, *, start=0):
        raise AssertionError("no download needed: weights already present")


def _verifying_installer() -> ModelInstaller:
    """The real installer and ``PinnedFetch``: files on disk are sha256-verified, and any
    download fails the test."""
    return ModelInstaller(fetch=PinnedFetch(_PoisonFetcher()))


class _FakeProbe:
    registry_name = "cpu"

    def list_devices(self):
        return []


async def test_weights_fetched_under_another_models_dir_are_fetched_again(tmp_path):
    """``--models-dir`` moved: the library's "present" was another folder, so the pick fetches
    into this one rather than starting a worker on an empty folder."""
    from omnia_infer.server.services.jobs.fetch_weights import FetchWeightsStep

    _prepare(tmp_path, "llamacpp")
    library = ModelLibrary(tmp_path / "library.json")
    library.mark_weights("m", present=True, weights_mib=0,
                         weights_dir=tmp_path / "old" / "text" / "m")
    home = HomeLayout(tmp_path, tmp_path / "new")
    service = SelectionService(_catalog(), ModelOffer(BackendResolver()), library, home,
                               ModelManager({}), ConfigSwap(), SelectionStore(home.config_file),
                               model_installer=None,
                               worker_pool_factory=_worker_pool_factory(tmp_path, _env()),
                               job_board=JobBoard(), engine_service=_engine_service(tmp_path))
    fetches = []

    service._validate("text", ModelChoice("m", "cpu"), _env(), fetches)

    assert [type(step) for step in fetches] == [FetchWeightsStep]
    assert fetches[0].dest_dir == tmp_path / "new" / "text" / "m"


def _single_asset_catalog(asset):
    text = ModelSpec(id="m", kind=Kind.TEXT, name="m", licence="MIT",
                     variants=(ModelVariant("llamacpp", (Mode.CPU,), assets=(asset,),
                                            fit={Mode.CPU: ModeFit(1)}),))
    return ModelCatalog([text])


_BODY = b"0123456789"


async def test_weights_moved_intact_to_a_new_models_dir_are_verified_not_downloaded(tmp_path):
    """The same move, but the files travelled with it: the pick still schedules the fetch step,
    which verifies their sha256 once, downloads nothing, and points the record at them."""
    from omnia_infer.inference.catalog.models import PinnedAsset

    asset = PinnedAsset("http://example/m.gguf", len(_BODY), hashlib.sha256(_BODY).hexdigest())
    _prepare(tmp_path, "llamacpp")
    library = ModelLibrary(tmp_path / "library.json")
    library.mark_weights("m", present=True, weights_mib=0,
                         weights_dir=tmp_path / "old" / "text" / "m")
    home = HomeLayout(tmp_path, tmp_path / "new")
    new_dir = tmp_path / "new" / "text" / "m"
    new_dir.mkdir(parents=True)
    (new_dir / "m.gguf").write_bytes(_BODY)
    service = SelectionService(_single_asset_catalog(asset), ModelOffer(BackendResolver()),
                               library, home, ModelManager({}), ConfigSwap(),
                               SelectionStore(home.config_file),
                               model_installer=_verifying_installer(),
                               worker_pool_factory=_worker_pool_factory(tmp_path, _env()),
                               job_board=JobBoard(), engine_service=_engine_service(tmp_path))
    fetches = []

    service._validate("text", ModelChoice("m", "cpu"), _env(), fetches)
    for step in fetches:
        await step.run(MonotonicProgress(), CancelToken())

    assert len(fetches) == 1
    assert (new_dir / "m.gguf").read_bytes() == _BODY
    assert library.entry("m").weights_dir == str(new_dir)


async def test_a_picked_models_size_matched_corrupt_file_is_fetched_again(tmp_path):
    """A copy that arrived at full size but corrupt: the size-only listing check would call it
    present, but the pick verifies its sha256 and replaces it."""
    import contextlib

    from omnia_infer.inference.catalog.models import PinnedAsset

    class ServingFetcher:
        def __init__(self):
            self.calls = []

        @contextlib.contextmanager
        def stream(self, url, *, start=0):
            self.calls.append(start)
            yield 200, iter([_BODY])

    asset = PinnedAsset("http://example/m.gguf", len(_BODY), hashlib.sha256(_BODY).hexdigest())
    _prepare(tmp_path, "llamacpp")
    library = ModelLibrary(tmp_path / "library.json")
    home = HomeLayout(tmp_path)
    folder = home.model_dir("text", "m")
    folder.mkdir(parents=True)
    (folder / "m.gguf").write_bytes(b"x" * len(_BODY))
    library.mark_weights("m", present=True, weights_mib=0, weights_dir=folder)
    fetcher = ServingFetcher()
    service = SelectionService(_single_asset_catalog(asset), ModelOffer(BackendResolver()),
                               library, home, ModelManager({}), ConfigSwap(),
                               SelectionStore(home.config_file),
                               model_installer=ModelInstaller(fetch=PinnedFetch(fetcher)),
                               worker_pool_factory=_worker_pool_factory(tmp_path, _env()),
                               job_board=JobBoard(), engine_service=_engine_service(tmp_path))
    fetches = []

    service._validate("text", ModelChoice("m", "cpu"), _env(), fetches)
    for step in fetches:
        await step.run(MonotonicProgress(), CancelToken())

    assert fetcher.calls == [0]
    assert (folder / "m.gguf").read_bytes() == _BODY
