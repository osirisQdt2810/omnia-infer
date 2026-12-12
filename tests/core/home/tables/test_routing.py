"""``RoutingStore``: ``[routing]``'s profile fields are every model's defaults, a
``[routing."<id>"]`` table is laid over them key by key, and anything that cannot run is a
``ConfigError``."""

from __future__ import annotations

import pytest

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables import RoutingSettings, RoutingStore


def _store(tmp_path, text: str = "") -> RoutingStore:
    config = tmp_path / "config.toml"
    config.write_text(text, encoding="utf-8")
    return RoutingStore(config)


def test_with_no_table_every_model_gets_the_defaults(tmp_path):
    store = RoutingStore(tmp_path / "missing.toml")
    assert store.settings("qwen") == RoutingSettings()
    assert store.model_ids() == []
    assert RoutingSettings() == RoutingSettings(
        filters=("free_slot", "balanced"),
        scorers=(("prefix", 2.0), ("session", 1.0), ("load", 1.0)),
        picker="max_score", saturation="shadow", saturation_waiting=8)


def test_the_tables_fields_apply_to_every_model_and_a_model_table_key_by_key(tmp_path):
    store = _store(tmp_path, '[routing]\npicker = "round_robin"\nsaturation = "enforce"\n'
                             '[routing."qwen"]\nsaturation = "off"\nsaturation_waiting = 3\n')
    assert store.settings("other") == RoutingSettings(picker="round_robin", saturation="enforce")
    assert store.settings("qwen") == RoutingSettings(picker="round_robin", saturation="off",
                                                     saturation_waiting=3)
    assert store.model_ids() == ["qwen"]


def test_scorers_are_replaced_whole_and_keep_their_written_order(tmp_path):
    store = _store(tmp_path, '[routing]\nscorers = { load = 1, prefix = 3.5 }\n'
                             '[routing."qwen"]\nscorers = { session = 2.0, load = 0 }\n')
    assert store.settings("").scorers == (("load", 1.0), ("prefix", 3.5))
    assert store.settings("qwen").scorers == (("session", 2.0), ("load", 0.0))


def test_an_empty_filter_list_is_allowed(tmp_path):
    store = _store(tmp_path, '[routing."qwen"]\nfilters = []\nscorers = { load = 1.0 }\n')
    assert store.settings("qwen").filters == ()


@pytest.mark.parametrize("text, said", [
    ('[routing]\nunknown = 1\n', 'routing."unknown"'),
    ('[routing."qwen"]\npick = "max_score"\n', "unknown key"),
    ('[routing]\nfilters = "free_slot"\n', "filters must be a list"),
    ('[routing]\nfilters = ["free_slot", 2]\n', "filters must be a list"),
    ('[routing]\nscorers = ["load"]\n', "scorers must be a table"),
    ('[routing]\nscorers = { load = true }\n', "scorers.load must be a number"),
    ('[routing]\nscorers = { load = -1 }\n', "scorers.load must be a number"),
    ('[routing]\nscorers = { load = "1" }\n', "scorers.load must be a number"),
    ('[routing]\npicker = ""\n', "picker must be a name"),
    ('[routing]\npicker = 3\n', "picker must be a name"),
    ('[routing]\nsaturation = "on"\n', "saturation must be one of"),
    ('[routing."qwen"]\nsaturation_waiting = 0\n', "whole number of 1 or more"),
    ('[routing."qwen"]\nsaturation_waiting = 2.0\n', "whole number of 1 or more"),
])
def test_what_cannot_run_is_a_config_error(tmp_path, text, said):
    store = _store(tmp_path, text)
    model = "unknown" if "unknown = 1" in text else "qwen"
    with pytest.raises(ConfigError, match=said):
        store.settings(model)


def test_a_scalar_model_entry_is_refused(tmp_path):
    store = _store(tmp_path, '[routing]\nqwen = "round_robin"\n')
    with pytest.raises(ConfigError, match=r'\[routing\."qwen"\] must be a table'):
        store.settings("qwen")


def test_check_reads_every_table(tmp_path):
    _store(tmp_path, '[routing]\nsaturation = "shadow"\n[routing."a"]\npicker = "x"\n').check()
    with pytest.raises(ConfigError, match=r'\[routing\."b"\]'):
        _store(tmp_path, '[routing."a"]\npicker = "x"\n[routing."b"]\nfilters = 1\n').check()
    with pytest.raises(ConfigError, match=r"\[routing\] saturation"):
        _store(tmp_path, '[routing]\nsaturation = "loud"\n').check()


def test_overlap_credit_is_read_laid_over_and_checked(tmp_path):
    store = _store(tmp_path, '[routing]\noverlap_credit = 0.5\n[routing."m"]\noverlap_credit = 1\n')
    assert store.settings("").overlap_credit == 0.5
    assert store.settings("other").overlap_credit == 0.5
    assert store.settings("m").overlap_credit == 1.0
    assert RoutingStore(tmp_path / "none.toml").settings("m").overlap_credit == 1.0
    for wrong in ("0", "-0.5", "1.5", "true", '"high"', "nan"):
        with pytest.raises(ConfigError, match="overlap_credit"):
            _store(tmp_path, f"[routing]\noverlap_credit = {wrong}\n").settings("m")
