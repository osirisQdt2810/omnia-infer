"""``[tenants]``: each tenant's terms are the defaults with its own keys laid over them; a bad
key or value stops ``serve`` (ConfigError); ``put`` and ``remove`` rewrite only that family."""

from __future__ import annotations

import pytest

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables.tenants import TenancySettings, TenantPolicy, TenantStore


def _store(tmp_path, text: str = "") -> TenantStore:
    config = tmp_path / "config.toml"
    if text:
        config.write_text(text, encoding="utf-8")
    return TenantStore(config)


def test_no_table_is_tenancy_off(tmp_path):
    assert _store(tmp_path).settings() is None
    assert _store(tmp_path, "[routing]\npicker = \"max_score\"\n").settings() is None


def test_an_empty_table_is_tenancy_on_with_no_limits(tmp_path):
    settings = _store(tmp_path, "[tenants]\n").settings()
    assert settings == TenancySettings(TenantPolicy(), {}, {})
    assert settings.policy("anyone") == TenantPolicy()


def test_a_tenant_s_keys_are_laid_over_the_defaults_key_by_key(tmp_path):
    settings = _store(tmp_path, '[tenants]\nweight = 2\nrequests_per_minute = 60\n'
                                'models = ["qwen*"]\n\n[tenants."team-a"]\npriority = "high"\n'
                                'requests_per_minute = 0\n').settings()
    assert settings.defaults == TenantPolicy(weight=2.0, requests_per_minute=60,
                                             models=("qwen*",))
    assert settings.policy("team-a") == TenantPolicy(weight=2.0, priority="high",
                                                     requests_per_minute=0, models=("qwen*",))
    assert settings.policy("unnamed") == settings.defaults
    assert settings.raw == {"team-a": {"priority": "high", "requests_per_minute": 0}}


@pytest.mark.parametrize(("text", "said"), [
    ("[tenants.\"a\"]\nspeed = 1\n", "unknown key"),
    ("[tenants]\nweight = 0\n", "weight"),
    ("[tenants]\nweight = 1001\n", "weight"),
    ("[tenants]\nweight = true\n", "weight"),
    ("[tenants]\nweight = nan\n", "weight"),
    ("[tenants]\npriority = \"urgent\"\n", "priority"),
    ("[tenants]\nrequests_per_minute = -1\n", "requests_per_minute"),
    ("[tenants]\ntokens_per_minute = 1.5\n", "tokens_per_minute"),
    ("[tenants]\nconcurrent = true\n", "concurrent"),
    ("[tenants]\nmodels = \"qwen\"\n", "models"),
    ("[tenants]\nmodels = [\"\"]\n", "models"),
    ("[tenants]\nalice = 3\n", "must be a table"),
    ("[tenants.\"a b\"]\nweight = 1\n", "a tenant's name"),
    ("[tenants.\"" + "a" * 65 + "\"]\nweight = 1\n", "a tenant's name"),
    ("[tenants.\"bob\"]\ntokens_per_day = -5\n", "tokens_per_day"),
])
def test_every_bad_value_is_a_config_error(tmp_path, text, said):
    store = _store(tmp_path, text)
    with pytest.raises(ConfigError, match=said):
        store.settings()
    with pytest.raises(ConfigError):
        store.check()


def test_put_and_remove_round_trip_keeping_every_other_section(tmp_path):
    store = _store(tmp_path, '[server]\nport = 1\n\n[tenants]\nweight = 2\n\n'
                             '[tenants."old"]\nconcurrent = 3\n\n[routing]\npicker = "x"\n')
    settings = store.put("team.b", {"concurrent": 2, "models": ["a", "b*"]})
    assert settings.policy("team.b") == TenantPolicy(weight=2.0, concurrent=2,
                                                     models=("a", "b*"))
    assert store.settings() == settings
    assert store.put("old", {"priority": "low"}).policy("old") == TenantPolicy(
        weight=2.0, priority="low")
    text = (tmp_path / "config.toml").read_text(encoding="utf-8")
    assert "[server]" in text and '[routing]' in text and 'picker = "x"' in text
    assert store.remove("old").tenants.keys() == {"team.b"}
    assert store.remove("old") is None
    assert store.settings().raw == {"team.b": {"concurrent": 2, "models": ["a", "b*"]}}


def test_a_bad_put_writes_nothing(tmp_path):
    store = _store(tmp_path, "[tenants]\n")
    before = (tmp_path / "config.toml").read_text(encoding="utf-8")
    with pytest.raises(ConfigError):
        store.put("x", {"weight": -1})
    with pytest.raises(ConfigError):
        store.put("not ok", {})
    assert (tmp_path / "config.toml").read_text(encoding="utf-8") == before
