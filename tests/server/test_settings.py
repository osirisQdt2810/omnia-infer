"""The runtime settings a client may change: the idle timeout, its range, and its file."""

import json
import logging
import os
import stat

import pytest

from omnia_infer.server.settings import RuntimeSettings
from tests.helpers import posix_only


def test_without_a_file_the_config_value_is_used(tmp_path):
    settings = RuntimeSettings(tmp_path / "settings.json", 30)
    assert settings.idle_timeout_minutes == 30
    assert settings.idle_timeout_seconds == 1800
    assert settings.to_dict() == {"idle_timeout_minutes": 30, "default_idle_timeout_minutes": 30,
                                  "device_idle_timeout_minutes": {"cpu": 30, "gpu": 30}}


@posix_only
def test_a_change_is_written_privately_and_read_back(tmp_path):
    path = tmp_path / "state" / "settings.json"
    RuntimeSettings(path, 30).update({"idle_timeout_minutes": 7.5})

    assert json.loads(path.read_text()) == {"idle_timeout_minutes": 7.5}
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert not path.with_suffix(".tmp").exists()
    assert RuntimeSettings(path, 30).idle_timeout_minutes == 7.5


@pytest.mark.parametrize("raw", ["{not json", '{"idle_timeout_minutes": "ten"}',
                                 '{"idle_timeout_minutes": 0}', "[5]", ""])
def test_a_corrupt_file_falls_back_to_the_config_value(tmp_path, caplog, raw):
    path = tmp_path / "settings.json"
    path.write_text(raw)
    with caplog.at_level(logging.WARNING):
        settings = RuntimeSettings(path, 30)
    assert settings.idle_timeout_minutes == 30
    assert "settings.json" in caplog.text


@pytest.mark.parametrize("body", [
    {"idle_timeout_minutes": 0.5}, {"idle_timeout_minutes": 1441}, {"idle_timeout_minutes": True},
    {"idle_timeout_minutes": "10"}, {"idle_timeout_minutes": None}, {},
    {"idle_timeout_minutes": 10, "reaper": 1}, [10], 10, {"idle_timeout_minutes": float("nan")},
    {"idle_timeout_minutes": float("inf")},
])
def test_a_bad_change_is_refused_and_changes_nothing(tmp_path, body):
    path = tmp_path / "settings.json"
    settings = RuntimeSettings(path, 30)
    with pytest.raises(ValueError, match="between 1 and 1440"):
        settings.update(body)
    assert settings.idle_timeout_minutes == 30 and not path.exists()


@pytest.mark.parametrize("minutes", [1, 1440, 2.25])
def test_the_range_ends_and_fractions_are_allowed(tmp_path, minutes):
    settings = RuntimeSettings(tmp_path / "settings.json", 30)
    settings.update({"idle_timeout_minutes": minutes})
    assert settings.idle_timeout_minutes == minutes


class TestOneDeviceAlone:
    """0.5: the models on the GPU may hand it back sooner than a speech model on the CPU."""

    def test_a_device_gets_its_own_and_the_other_keeps_every_models(self, tmp_path):
        path = tmp_path / "settings.json"
        settings = RuntimeSettings(path, 30)
        settings.update({"idle_timeout_minutes": 10, "device": "gpu"})
        assert settings.idle_timeout_minutes_on("gpu") == 10
        assert settings.idle_timeout_seconds_on("gpu") == 600
        assert settings.idle_timeout_minutes_on("cpu") == settings.idle_timeout_minutes == 30
        assert json.loads(path.read_text()) == {
            "idle_timeout_minutes": 30, "device_idle_timeout_minutes": {"gpu": 10}}
        assert RuntimeSettings(path, 30).idle_timeout_minutes_on("gpu") == 10

    def test_every_models_timeout_replaces_a_devices_own(self, tmp_path):
        """What a 0.4 client sets is the whole server's, as it was then."""
        settings = RuntimeSettings(tmp_path / "settings.json", 30)
        settings.update({"idle_timeout_minutes": 10, "device": "gpu"})
        settings.update({"idle_timeout_minutes": 45})
        assert settings.to_dict()["device_idle_timeout_minutes"] == {"cpu": 45, "gpu": 45}
        assert json.loads((tmp_path / "settings.json").read_text()) == {
            "idle_timeout_minutes": 45}

    @pytest.mark.parametrize("body", [{"idle_timeout_minutes": 10, "device": "tpu"},
                                      {"device": "gpu"},
                                      {"idle_timeout_minutes": 0, "device": "gpu"}])
    def test_anything_else_is_refused_and_changes_nothing(self, tmp_path, body):
        settings = RuntimeSettings(tmp_path / "settings.json", 30)
        with pytest.raises(ValueError, match="between 1 and 1440"):
            settings.update(body)
        assert not (tmp_path / "settings.json").exists()

    def test_a_bad_devices_entry_in_the_file_is_ignored(self, tmp_path):
        path = tmp_path / "settings.json"
        path.write_text(json.dumps({"idle_timeout_minutes": 20, "device_idle_timeout_minutes":
                                    {"gpu": 0, "tpu": 5, "cpu": 7}}))
        settings = RuntimeSettings(path, 30)
        assert (settings.idle_timeout_minutes_on("gpu"), settings.idle_timeout_minutes_on("cpu")
                ) == (20, 7)
