"""The hand-written ``[[models]]`` table: each entry read and checked by ``SectionReader``."""

import pytest

import omnia_infer.devices.probes  # noqa: F401 - registers MLX, which a shipped config uses
from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home import ROOT, SectionReader
from omnia_infer.inference.engines.base import ENGINES

try:  # stdlib from 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
    import tomli as tomllib  # type: ignore[no-redef]

READER = SectionReader()


def _model(**fields):
    return {"id": "m", "kind": "text", "engine": "vllm", "port": 8722, **fields}


def _read(**fields):
    return READER.model(_model(**fields), 0)


def test_every_shipped_configs_models_load():
    """Options included, as each model's engine reads them: `serve` refuses what they refuse."""
    configs = sorted((ROOT / "configs").glob("*.toml"))
    assert configs
    for path in configs:
        raw = tomllib.loads(path.read_text(encoding="utf-8")).get("models", [])
        assert raw, path
        for index, entry in enumerate(raw):
            spec = READER.model(entry, index)
            ENGINES.get(spec.engine)().check_options(spec)


@pytest.mark.parametrize("raw, message", [
    ({"id": "m", "kind": "audio", "engine": "vllm", "port": 1}, "kind"),
    ({"id": "m", "kind": "text", "port": 1}, "missing 'engine'"),
    ({"id": "m", "kind": "text", "engine": "e", "bogus": 1}, "unknown key"),
])
def test_an_entry_that_cannot_run_is_refused(raw, message):
    with pytest.raises(ConfigError, match=message):
        READER.model(raw, 0)


def test_a_model_names_no_port_at_all_is_fine():
    """The WorkerPool always picks its own free loopback port; a fixed one is no longer read
    back by anything, so an entry that never names one is not a mistake."""
    assert READER.model({"id": "m", "kind": "text", "engine": "vllm"}, 0).port == 0


@pytest.mark.parametrize("bad", ["Qwen/Qwen2.5-1.5B", "", ".hidden", "-x", "a b", "a" * 65, 7])
def test_an_id_that_cannot_name_a_log_file_is_refused(bad):
    """The id names the model's log file: "Qwen/Qwen2.5-1.5B" loaded, and every start failed."""
    with pytest.raises(ConfigError, match="id"):
        _read(id=bad)


@pytest.mark.parametrize("good", ["qwen2.5-14b-instruct-awq", "qwen2.5-1.5b-instruct-q4_k_m",
                                  "M", "a" * 64])
def test_an_id_made_of_file_name_characters_is_accepted(good):
    assert _read(id=good).id == good


@pytest.mark.parametrize("port", [0, 65536, -1, "8722", 8722.5, True])
def test_a_model_port_out_of_range_is_refused(port):
    with pytest.raises(ConfigError, match="port"):
        _read(port=port)


@pytest.mark.parametrize("required", ["14500", -1, 1.5, True])
def test_the_memory_a_model_needs_is_a_whole_number(required):
    """Accepted as "14500", it loaded, and then every start failed comparing it with a number."""
    with pytest.raises(ConfigError, match="required_mib"):
        _read(required_mib=required)


def test_a_model_may_need_no_memory_at_all():
    assert _read(required_mib=0).required_mib == 0


def _busy(**override):
    return _read(required_mib=15500,
                 options={"model": "x", "extra_args": ["--n-cpu-moe", "8", "-np", "2"],
                          "max_model_len": 8192},
                 when_cpu_busy=override)


def test_the_busy_cpu_settings_are_laid_over_the_models_own():
    """Shallowly: a list it names replaces the model's whole, an option it does not name stays."""
    model = _busy(required_mib=19000, options={"extra_args": ["-np", "2"]})
    busy = model.profile(cpu_busy=True)
    assert (busy.required_mib, busy.options) == (
        19000, {"model": "x", "extra_args": ["-np", "2"], "max_model_len": 8192})
    assert model.profile(cpu_busy=False) is model
    assert model.options["extra_args"] == ["--n-cpu-moe", "8", "-np", "2"]


def test_busy_cpu_settings_without_required_mib_keep_the_models_own():
    assert _busy(options={"max_model_len": 4096}).profile(cpu_busy=True).required_mib == 15500


@pytest.mark.parametrize("override, message", [
    ({"required_mib": 19000, "extra_args": []}, "unknown key"),
    ({"required_mib": "19000"}, "required_mib"),
    ({"required_mib": -1}, "required_mib"),
    ({"options": ["-np", "2"]}, "options must be a table"),
])
def test_busy_cpu_settings_that_cannot_run_are_refused(override, message):
    with pytest.raises(ConfigError, match=f"when_cpu_busy.*{message}"):
        _busy(**override)


def test_busy_cpu_settings_must_be_a_table():
    with pytest.raises(ConfigError, match="when_cpu_busy: must be a table"):
        _read(when_cpu_busy=19000)


def test_a_model_may_name_its_own_probe():
    assert _read(probe="cpu").probe == "cpu"
    assert _read().probe == ""
    with pytest.raises(ConfigError, match="probe must be"):
        _read(probe=3)


def test_a_speech_model_is_a_kind_of_its_own():
    assert _read(kind="stt", options={"model": "x"}).kind == "stt"
