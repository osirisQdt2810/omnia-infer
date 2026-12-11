from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables import (
    LOG_FORMAT_ENV,
    LOG_FORMATS,
    ContextSettings,
    ContextStore,
    DevicesStore,
    LoggingStore,
    QueueStore,
    ReplicaStore,
    TomlTable,
)


def test_writing_then_reading_round_trips(tmp_path):
    table = TomlTable(tmp_path / "config.toml", "example")
    content = {"text": {"model": "qwen3-4b", "mode": "gpu"}, "names": ["a", "b"]}
    table.write(content)
    assert table.read() == content


def test_writing_keeps_every_other_section(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[server]\nport = 8721\n\n[devices]\nprobe = "cpu"\n', encoding="utf-8")
    TomlTable(config, "example").write({"key": "value"})
    text = config.read_text(encoding="utf-8")
    assert "[server]" in text and "port = 8721" in text
    assert "[devices]" in text and 'probe = "cpu"' in text
    assert "[example]" in text


def test_a_second_write_replaces_the_first(tmp_path):
    table = TomlTable(tmp_path / "config.toml", "example")
    table.write({"key": "a"})
    table.write({"key": "b"})
    assert table.read() == {"key": "b"}


def test_a_family_write_replaces_every_subtable_and_keeps_the_rest(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[server]\nport = 8721\n\n[x]\na = 1\n\n[x."old"]\nb = 2\n\n'
                      '[x.bare]\nc = 3\n\n[xy]\nkept = true\n\n[[models]]\nid = "m"\n',
                      encoding="utf-8")
    table = TomlTable(config, "x")
    table.write({"a": 5}, subtables={"new.one": {"b": 6}, "two": {}})
    text = config.read_text(encoding="utf-8")
    assert '[x."old"]' not in text and "[x.bare]" not in text
    assert "[server]" in text and "[xy]" in text and "[[models]]" in text
    assert table.read() == {"a": 5, "new.one": {"b": 6}, "two": {}}


def test_a_plain_write_keeps_the_subtables(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[x]\na = 1\n\n[x."kept"]\nb = 2\n', encoding="utf-8")
    TomlTable(config, "x").write({"a": 2})
    assert '[x."kept"]' in config.read_text(encoding="utf-8")


def test_a_table_is_present_only_when_written(tmp_path):
    config = tmp_path / "config.toml"
    assert not TomlTable(config, "x").present()
    config.write_text("[y]\n", encoding="utf-8")
    assert not TomlTable(config, "x").present()
    config.write_text("[x]\n", encoding="utf-8")
    assert TomlTable(config, "x").present() and TomlTable(config, "x").read() == {}


def test_no_file_reads_as_empty(tmp_path):
    assert TomlTable(tmp_path / "config.toml", "example").read() == {}


class TestDevicesExclusive:
    """``[devices] exclusive``: on unless the operator writes ``false``."""

    def test_it_is_on_by_default(self, tmp_path):
        assert DevicesStore(tmp_path / "config.toml").exclusive() is True

    def test_the_operator_can_turn_it_off(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text("[devices]\nexclusive = false\n", encoding="utf-8")
        assert DevicesStore(config).exclusive() is False

    def test_anything_but_true_or_false_is_a_config_error(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text('[devices]\nexclusive = "no"\n', encoding="utf-8")
        with pytest.raises(ConfigError, match="exclusive"):
            DevicesStore(config).exclusive()


def _devices(tmp_path, table: str = "", **environ) -> DevicesStore:
    config = tmp_path / "config.toml"
    config.write_text(f"[devices]\n{table}\n", encoding="utf-8")
    return DevicesStore(config, environ=environ)


class TestMaxGpus:
    """``max_gpus``: how many GPUs the server holds at once; the environment wins."""

    def test_it_is_one_by_default(self, tmp_path):
        assert _devices(tmp_path).max_gpus() == 1

    def test_the_config_sets_it(self, tmp_path):
        assert _devices(tmp_path, "max_gpus = 2").max_gpus() == 2

    def test_the_environment_wins_over_the_config(self, tmp_path):
        store = _devices(tmp_path, "max_gpus = 2", OMNIA_INFER_MAX_GPUS="3")
        assert store.max_gpus() == 3

    @pytest.mark.parametrize("table, environ", [("max_gpus = 0", {}), ("max_gpus = 1.5", {}),
                                                ('max_gpus = "two"', {}),
                                                ("", {"OMNIA_INFER_MAX_GPUS": "x"})])
    def test_anything_but_a_whole_number_of_one_or_more_is_a_config_error(self, tmp_path,
                                                                           table, environ):
        with pytest.raises(ConfigError, match="max_gpus"):
            _devices(tmp_path, table, **environ).max_gpus()


class TestMaxOffload:
    """``max_offload``: the largest share of a model's weights kept in system RAM."""

    def test_it_is_a_quarter_by_default(self, tmp_path):
        assert _devices(tmp_path).max_offload() == 0.25

    def test_the_config_and_then_the_environment_set_it(self, tmp_path):
        assert _devices(tmp_path, "max_offload = 0").max_offload() == 0.0
        store = _devices(tmp_path, "max_offload = 0", OMNIA_INFER_MAX_OFFLOAD="0.4")
        assert store.max_offload() == 0.4

    @pytest.mark.parametrize("table", ["max_offload = 1.5", "max_offload = -0.1",
                                       'max_offload = "lots"', "max_offload = true"])
    def test_anything_outside_zero_to_one_is_a_config_error(self, tmp_path, table):
        with pytest.raises(ConfigError, match="max_offload"):
            _devices(tmp_path, table).max_offload()


class TestLoadWait:
    def test_it_is_five_minutes_by_default(self, tmp_path):
        assert QueueStore(tmp_path / "config.toml").load_wait_seconds() == 300.0

    def test_the_config_sets_it(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text("[queue]\nload_wait_seconds = 60\n", encoding="utf-8")
        assert QueueStore(config).load_wait_seconds() == 60.0

    def test_zero_or_a_word_is_a_config_error(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text("[queue]\nload_wait_seconds = 0\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="load_wait_seconds"):
            QueueStore(config).load_wait_seconds()


def _context(tmp_path, table: str = "", **environ) -> ContextStore:
    config = tmp_path / "config.toml"
    config.write_text(table, encoding="utf-8")
    return ContextStore(config, environ=environ)


class TestContext:
    """``[context."<model id>"]``: a text model's window, slots and KV cache type; the
    environment's ``OMNIA_INFER_CTX_SIZE`` is every model's ``ctx_size`` its table leaves."""

    QWEN = '[context."qwen3-4b-instruct-2507-q4_k_m"]\n'

    def test_nothing_written_is_nothing_set(self, tmp_path):
        settings = _context(tmp_path).settings("qwen3-4b-instruct-2507-q4_k_m")
        assert settings == ContextSettings() and not settings

    def test_a_models_table_sets_all_three(self, tmp_path):
        store = _context(tmp_path, self.QWEN + 'ctx_size = 32768\nparallel = 1\n'
                                              'kv_cache_type = "q8_0"\n')
        assert store.model_ids() == ["qwen3-4b-instruct-2507-q4_k_m"]
        assert store.settings("qwen3-4b-instruct-2507-q4_k_m") == ContextSettings(32768, 1,
                                                                                  "q8_0")
        assert not store.settings("gemma-4-26b-a4b-it")

    def test_the_environment_sizes_every_model_its_table_does_not(self, tmp_path):
        store = _context(tmp_path, self.QWEN + "parallel = 2\n", OMNIA_INFER_CTX_SIZE="65536")
        assert store.settings("qwen3-4b-instruct-2507-q4_k_m") == ContextSettings(65536, 2)
        assert store.settings("gemma-4-26b-a4b-it") == ContextSettings(65536)

    def test_a_models_own_ctx_size_wins_over_the_environment(self, tmp_path):
        store = _context(tmp_path, self.QWEN + "ctx_size = 16384\n",
                         OMNIA_INFER_CTX_SIZE="65536")
        assert store.settings("qwen3-4b-instruct-2507-q4_k_m").ctx_size == 16384

    @pytest.mark.parametrize("body, says", [
        ('ctx_size = "big"\n', "ctx_size must be a whole number"),
        ("ctx_size = 0\n", "ctx_size must be a whole number of 1 or more"),
        ("ctx_size = 32768.0\n", "ctx_size must be a whole number"),
        ("parallel = 0\n", "parallel must be a whole number of 1 or more"),
        ("parallel = true\n", "parallel must be a whole number"),
        ('kv_cache_type = "q5_1"\n', "kv_cache_type must be one of f16, q8_0, q4_0"),
        ("ctx = 32768\n", "unknown key"),
    ])
    def test_a_value_it_cannot_run_is_a_config_error(self, tmp_path, body, says):
        store = _context(tmp_path, self.QWEN + body)
        with pytest.raises(ConfigError, match=says):
            store.settings("qwen3-4b-instruct-2507-q4_k_m")
        with pytest.raises(ConfigError, match=says):
            store.check()

    def test_a_model_entry_that_is_no_table_is_a_config_error(self, tmp_path):
        with pytest.raises(ConfigError, match="must be a table"):
            _context(tmp_path, '[context]\nqwen = 32768\n').check()

    def test_an_environment_value_that_is_no_whole_number_is_a_config_error(self, tmp_path):
        with pytest.raises(ConfigError, match="OMNIA_INFER_CTX_SIZE"):
            _context(tmp_path, OMNIA_INFER_CTX_SIZE="32k").check()


class TestReplicas:
    """``[replicas."<model id>"] max``: how many replicas of one model may run at once."""

    @staticmethod
    def _store(tmp_path, table: str = "") -> ReplicaStore:
        config = tmp_path / "config.toml"
        config.write_text(table, encoding="utf-8")
        return ReplicaStore(config)

    def test_one_unless_set(self, tmp_path):
        assert self._store(tmp_path).max_replicas("qwen") == 1

    def test_a_models_max(self, tmp_path):
        store = self._store(tmp_path, '[replicas."qwen"]\nmax = 2\n')
        assert store.max_replicas("qwen") == 2 and store.max_replicas("other") == 1
        store.check()

    @pytest.mark.parametrize("table, says", [
        ('[replicas."qwen"]\nmost = 2\n', "unknown key"),
        ("[replicas]\nqwen = 2\n", "must be a table"),
        ('[replicas."qwen"]\nmax = 0\n', "max must be a whole number of 1 or more"),
        ('[replicas."qwen"]\nmax = true\n', "max must be a whole number"),
        ('[replicas."qwen"]\nmax = 1.5\n', "max must be a whole number"),
    ])
    def test_a_value_it_cannot_run_is_a_config_error(self, tmp_path, table, says):
        store = self._store(tmp_path, table)
        with pytest.raises(ConfigError, match=says):
            store.max_replicas("qwen")
        with pytest.raises(ConfigError, match=says):
            store.check()


class TestLoggingFormat:
    """``[logging] format``: text unless the operator says json; the environment first."""

    def test_it_is_text_by_default(self, tmp_path):
        assert LoggingStore(tmp_path / "config.toml", environ={}).format() == "text"

    def test_the_operator_can_choose_json(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text('[logging]\nformat = "json"\n', encoding="utf-8")
        assert LoggingStore(config, environ={}).format() == "json"

    def test_the_environment_comes_first(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text('[logging]\nformat = "text"\n', encoding="utf-8")
        assert LoggingStore(config, environ={LOG_FORMAT_ENV: "json"}).format() == "json"

    def test_its_formats_are_the_ones_the_log_setup_takes(self):
        from omnia_infer.core.telemetry import FORMATS

        assert LOG_FORMATS == FORMATS

    def test_the_config_store_imports_nothing_of_telemetry(self):
        import omnia_infer

        source = str(Path(omnia_infer.__file__).resolve().parents[1])
        env = {**os.environ, "PYTHONPATH": source}
        loaded = subprocess.run(
            [sys.executable, "-c", "import sys, omnia_infer.core.home; "
             "print(any(m.startswith('omnia_infer.core.telemetry') for m in sys.modules))"],
            capture_output=True, text=True, env=env, check=True).stdout.strip()
        assert loaded == "False"

    @pytest.mark.parametrize("written, environ", [('format = "yaml"', {}),
                                                  ("format = 1", {}),
                                                  ("", {LOG_FORMAT_ENV: "xml"})])
    def test_anything_else_is_a_config_error(self, tmp_path, written, environ):
        config = tmp_path / "config.toml"
        config.write_text(f"[logging]\n{written}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="log format"):
            LoggingStore(config, environ=environ).format()


class TestNodesStore:
    """``[nodes]``: absent or empty is no nodes; a listener off loopback needs its certificate;
    IPv6 is read; a bad lease or listen is a config error."""

    @staticmethod
    def _settings(tmp_path, text):
        from omnia_infer.core.home import NodesStore

        (tmp_path / "config.toml").write_text(text)
        return NodesStore(tmp_path / "config.toml").settings()

    def test_absent_or_empty_is_no_nodes(self, tmp_path):
        assert self._settings(tmp_path, "") is None
        assert self._settings(tmp_path, '[nodes]\nlisten = ""\n') is None

    def test_the_defaults_and_a_loopback_listener_without_tls(self, tmp_path):
        from omnia_infer.core.home import NodeSettings

        settings = self._settings(tmp_path, '[nodes]\nlisten = "127.0.0.1:8723"\n')
        assert settings == NodeSettings("127.0.0.1", 8723)
        assert settings.loopback and settings.lease_seconds == 5.0 and settings.slices == ()

    def test_everything_set(self, tmp_path):
        settings = self._settings(tmp_path, '[nodes]\nlisten = "[::]:8723"\ntls_cert = "c.pem"\n'
                                            'tls_key = "k.pem"\nca = "ca.pem"\n'
                                            'slices = ["nvidia"]\nlease_seconds = 3\n')
        assert (settings.host, settings.port, settings.tls_cert, settings.ca) == (
            "::", 8723, "c.pem", "ca.pem")
        assert settings.slices == ("nvidia",) and settings.lease_seconds == 3.0
        assert not settings.loopback

    @pytest.mark.parametrize("text, why", [
        ('[nodes]\nlisten = "0.0.0.0:8723"\n', "tls_cert and tls_key are required"),
        ('[nodes]\nlisten = "0.0.0.0:8723"\ntls_cert = "c.pem"\n', "tls_key are required"),
        ('[nodes]\nlisten = "127.0.0.1:8723"\nlease_seconds = 1\n', "lease_seconds"),
        ('[nodes]\nlisten = "127.0.0.1:8723"\nlease_seconds = true\n', "lease_seconds"),
        ('[nodes]\nlisten = "127.0.0.1:8723"\nlease_seconds = inf\n', "lease_seconds"),
        ('[nodes]\nlisten = "127.0.0.1:8723"\nlease_seconds = nan\n', "lease_seconds"),
        ('[nodes]\nlisten = "8723"\n', "host:port"),
        ('[nodes]\nlisten = "h:99999"\n', "host:port"),
        ('[nodes]\nlisten = 8723\n', "a string"),
        ('[nodes]\nlisten = "127.0.0.1:8723"\nslices = "nvidia"\n', "slice names"),
        ('[nodes]\nlisten = "127.0.0.1:8723"\nca = 1\n', "a path"),
    ])
    def test_what_cannot_be_run_is_a_config_error(self, tmp_path, text, why):
        with pytest.raises(ConfigError, match=why):
            self._settings(tmp_path, text)


def test_a_header_with_a_trailing_comment_is_a_section_of_its_own(tmp_path):
    """A family write must keep ``[devices] # hardware`` and its keys (CodeRabbit, #58)."""
    config = tmp_path / "config.toml"
    config.write_text('[x]\na = 1\n\n[x."old"] # gone\nb = 2\n\n[devices] # hardware\n'
                      'max_gpus = 2\n\n[[models]] # one\nid = "m"\n', encoding="utf-8")
    TomlTable(config, "x").write({"a": 3}, subtables={"new": {"c": 4}})
    text = config.read_text(encoding="utf-8")
    assert "[devices] # hardware" in text and "max_gpus = 2" in text
    assert "[[models]] # one" in text and '[x."old"]' not in text
    assert TomlTable(config, "devices").read() == {"max_gpus": 2}


class TestGatewayStore:
    """``[gateway] workers``: 1 unless set, a whole number from 1 to 32."""

    def _settings(self, tmp_path, text: str):
        from omnia_infer.core.home import GatewayStore

        (tmp_path / "config.toml").write_text(text, encoding="utf-8")
        return GatewayStore(tmp_path / "config.toml").settings()

    def test_absent_is_one_worker(self, tmp_path):
        assert self._settings(tmp_path, "").workers == 1

    def test_a_whole_number_up_to_32_is_taken(self, tmp_path):
        assert self._settings(tmp_path, "[gateway]\nworkers = 32\n").workers == 32

    @pytest.mark.parametrize("raw", ["0", "33", "1.5", "true", '"4"'])
    def test_anything_else_is_refused(self, tmp_path, raw):
        from omnia_infer.core.errors import ConfigError

        with pytest.raises(ConfigError, match=r"\[gateway\] workers must be a whole number"):
            self._settings(tmp_path, f"[gateway]\nworkers = {raw}\n")
