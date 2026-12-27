"""``TenantService``: every tenant (configured, holding tokens, or seen) with its terms, tokens,
what it has left and its usage; ``put`` and ``delete`` write ``[tenants]`` and update the ledger
live; with tenancy off every call is ``not_configured``."""

from __future__ import annotations

import pytest

from omnia_infer.core.errors import BadRequest, NotConfigured, NotFound
from omnia_infer.core.home.tenants import TenantStore
from omnia_infer.inference.serving.ledger import QuotaLedger
from omnia_infer.inference.serving.quota.gate import QuotaGate
from omnia_infer.server.services.tenancy.tenants import TenantService
from omnia_infer.server.services.tenancy.tokens import TokenStore


def _service(tmp_path, config="[tenants]\nrequests_per_minute = 10\n\n"
                              '[tenants."team-a"]\nconcurrent = 2\n'):
    config_file = tmp_path / "config.toml"
    config_file.write_text(config, encoding="utf-8")
    store = TenantStore(config_file)
    ledger = QuotaLedger(store.settings())
    tokens = TokenStore(tmp_path / "tokens.json")
    return TenantService(store, tokens, ledger, QuotaGate(ledger)), tokens, ledger


async def test_list_and_get_show_terms_tokens_now_and_usage(tmp_path):
    service, tokens, _ledger = _service(tmp_path)
    tokens.issue("app-1", tenant="team-a")
    tokens.issue("app-2", tenant="team-a")
    tokens.issue("solo")
    (await service.gate.admit("team-a", "m")).end(None)
    assert [t["name"] for t in service.list()] == ["solo", "team-a"]
    team = service.get("team-a")
    assert team["configured"] and team["tokens"] == ["app-1", "app-2"]
    assert team["policy"]["concurrent"] == 2 and team["policy"]["requests_per_minute"] == 10
    assert team["now"] == {"in_flight": 0, "requests_left": 9, "tokens_left": None,
                           "tokens_left_today": None, "slots_held": 0}
    [(day, usage)] = team["usage"].items()
    assert usage["requests"] == 1
    assert not service.get("solo")["configured"]
    with pytest.raises(NotFound):
        service.get("nobody")


def test_put_and_delete_write_the_table_and_update_the_ledger_live(tmp_path):
    service, _tokens, ledger = _service(tmp_path)
    shown = service.put("team-b", {"priority": "low", "models": ["qwen*"]})
    assert shown["configured"] and shown["policy"]["models"] == ["qwen*"]
    assert ledger.policy("team-b").priority == "low"
    assert TenantStore(tmp_path / "config.toml").settings().policy("team-b").priority == "low"
    assert service.delete("team-b") == {"name": "team-b", "deleted": True}
    assert ledger.policy("team-b").priority == "normal"
    with pytest.raises(NotFound):
        service.delete("team-b")


@pytest.mark.parametrize("fields", [{"weight": 0}, {"speed": 1}, [1, 2], {"models": "x"}])
def test_a_bad_put_is_400_and_writes_nothing(tmp_path, fields):
    service, _tokens, _ledger = _service(tmp_path)
    before = (tmp_path / "config.toml").read_text(encoding="utf-8")
    with pytest.raises(BadRequest):
        service.put("team-b", fields)
    with pytest.raises(BadRequest):
        service.put("bad name", {})
    assert (tmp_path / "config.toml").read_text(encoding="utf-8") == before


def test_off_every_call_is_not_configured(tmp_path):
    service = TenantService(TenantStore(tmp_path / "config.toml"),
                            TokenStore(tmp_path / "tokens.json"), None, None)
    for call in (service.list, lambda: service.get("a"), lambda: service.put("a", {}),
                 lambda: service.delete("a")):
        with pytest.raises(NotConfigured, match=r"add a \[tenants\] table"):
            call()
