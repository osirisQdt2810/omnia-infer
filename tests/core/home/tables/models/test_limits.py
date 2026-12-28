from __future__ import annotations

import pytest

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables import ContextSettings, ContextStore, ReplicaStore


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
