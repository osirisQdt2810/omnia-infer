"""``SettingsService.update``: an idle timeout outside 1..1440 minutes is refused, nothing
written — a use-only key's own denial of service otherwise (0 stops every model at the next
idle check)."""

from __future__ import annotations

import dataclasses

import pytest
from omnia_infer_client.schemas.admin.settings import IdlePolicy, ServerSettings

from omnia_infer.services.admin.settings_service import SettingsService
from omnia_infer.services.failures import BadRequest


def _service(tmp_path) -> SettingsService:
    return SettingsService(tmp_path / "settings.json")


@pytest.mark.parametrize("minutes", [0, -5, 1441, 100_000])
def test_an_out_of_range_minutes_is_refused_and_nothing_is_written(tmp_path, minutes):
    service = _service(tmp_path)

    with pytest.raises(BadRequest):
        service.update(ServerSettings(idle=IdlePolicy(minutes=minutes)))

    assert service.get().idle.minutes == 30.0  # the untouched default


def test_an_out_of_range_per_device_minutes_is_also_refused(tmp_path):
    service = _service(tmp_path)

    with pytest.raises(BadRequest):
        service.update(ServerSettings(idle=IdlePolicy(minutes=30, by_device={"gpu": 0})))


@pytest.mark.parametrize("minutes", [1, 1440, 60])
def test_the_boundary_and_an_ordinary_value_are_accepted(tmp_path, minutes):
    service = _service(tmp_path)

    updated = service.update(ServerSettings(idle=IdlePolicy(minutes=minutes)))

    assert updated.idle.minutes == minutes
    assert service.get().idle.minutes == minutes


def test_update_persists_across_a_restart(tmp_path):
    _service(tmp_path).update(ServerSettings(idle=IdlePolicy(minutes=45)))

    reloaded = _service(tmp_path)

    assert reloaded.get().idle.minutes == 45


def test_a_refused_update_keeps_the_file_on_disk_unchanged(tmp_path):
    path = tmp_path / "settings.json"
    service = SettingsService(path)
    service.update(ServerSettings(idle=IdlePolicy(minutes=20)))
    before = path.read_text(encoding="utf-8")

    with pytest.raises(BadRequest):
        service.update(ServerSettings(idle=IdlePolicy(minutes=0)))

    assert path.read_text(encoding="utf-8") == before
    assert dataclasses.asdict(service.get())["idle"]["minutes"] == 20
