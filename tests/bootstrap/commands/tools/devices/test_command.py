"""``omnia-infer devices``: each device's verdict under the home's own ``[devices] exclusive``,
the same one ``serve`` reaches from that config."""

from __future__ import annotations

import pytest

from omnia_infer import cli
from omnia_infer.core.devices import Device
from tests.helpers import fake_probe


@pytest.fixture
def shared_card(monkeypatch):
    """One card holding another user's compute process."""
    import omnia_infer.core.devices as devices

    card = Device("nvidia", 0, "A5000", 24564, memory_used_mib=900, has_compute_apps=True,
                  owners_known=True, foreign_apps=1)
    monkeypatch.setattr(devices, "detect", lambda name="auto": fake_probe([card]))


def _devices(home, capsys) -> str:
    assert cli.main(["devices", "--home", str(home)]) == 0
    return capsys.readouterr().out


def test_by_default_another_users_card_is_not_ours(tmp_path, shared_card, capsys):
    assert "(in use by another user)" in _devices(tmp_path, capsys)


def test_turned_off_in_the_homes_config_it_says_so(tmp_path, shared_card, capsys):
    (tmp_path / "config.toml").write_text("[devices]\nexclusive = false\n", encoding="utf-8")
    said = _devices(tmp_path, capsys)
    assert "[devices] exclusive = false" in said
    assert "in use by another user" not in said
