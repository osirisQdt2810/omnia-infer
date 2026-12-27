"""The route table's messages: a profile round-trips through settings (zero values read as the
defaults), the wire writes mode and saturation as enum names and reads unknown ones as
unspecified, and a snapshot finds a model's row."""

from __future__ import annotations

import json

from omnia_infer.core.home.tables import RoutingSettings
from omnia_infer.inference.serving.routing.table.routes import (
    ROUTING_WIRE,
    AdmissionLimits,
    ModelRoutes,
    ReplicaGauges,
    RouteProfile,
    RouteReplica,
    RouteState,
    RouteTableSnapshot,
    ScorerWeight,
)


def _row(model="qwen3-4b", mode="gpu", **kwargs) -> ModelRoutes:
    return ModelRoutes(model, mode, "text", "vllm", 2, RouteProfile.of(RoutingSettings()),
                       AdmissionLimits(4, 16, 30.0, 300.0), **kwargs)


class TestProfile:
    def test_settings_round_trip(self):
        custom = RoutingSettings(filters=("free_slot",), scorers=(("load", 1.0),),
                                 picker="round_robin", saturation="enforce",
                                 saturation_waiting=3)
        for settings in (RoutingSettings(), custom):
            assert RouteProfile.of(settings).settings() == settings

    def test_zero_values_read_as_the_defaults(self):
        settings = RouteProfile(scorers=(ScorerWeight("load", 1.0),)).settings()
        assert settings.filters == ()
        assert settings.picker == "max_score"
        assert settings.saturation == "shadow"
        assert settings.saturation_waiting == 8
        assert settings.overlap_credit == 1.0

    def test_the_overlap_credit_travels_and_the_default_stays_off_the_wire(self):
        assert "overlap_credit" not in ROUTING_WIRE.encode(RouteProfile.of(RoutingSettings()))
        half = RoutingSettings(overlap_credit=0.5)
        profile = RouteProfile.of(half)
        assert ROUTING_WIRE.encode(profile)["overlap_credit"] == 0.5
        assert ROUTING_WIRE.decode(RouteProfile, ROUTING_WIRE.encode(profile)).settings() == half
        for wrong in (-1.0, 2.0):
            assert RouteProfile(overlap_credit=wrong).settings().overlap_credit == 1.0


class TestWire:
    def test_round_trip(self):
        row = _row(replicas=(RouteReplica("a/1", RouteState.READY, "gpu-b", "nvidia:0",
                                          "nvidia", "http://127.0.0.1:41873", False,
                                          ReplicaGauges(0, None, 0.25)),
                             RouteReplica("b/2", RouteState.STARTING)))
        snapshot = RouteTableSnapshot(1073741829, 7, (row,))
        assert ROUTING_WIRE.loads(RouteTableSnapshot, ROUTING_WIRE.dumps(snapshot)) == snapshot

    def test_mode_and_saturation_travel_as_enum_names(self):
        data = ROUTING_WIRE.encode(_row())
        assert data["mode"] == "MODE_GPU"
        assert data["profile"]["saturation"] == "SATURATION_MODE_SHADOW"
        assert ROUTING_WIRE.encode(ReplicaGauges(kv_usage=0.5)) == {"kv_usage_fraction": 0.5}

    def test_unknown_enum_names_read_as_unspecified(self):
        data = ROUTING_WIRE.encode(_row(replicas=(RouteReplica("a/1", RouteState.READY),)))
        data["mode"] = "MODE_NPU"
        data["profile"]["saturation"] = "SATURATION_MODE_LOUD"
        data["replicas"][0]["state"] = "ROUTE_STATE_PAUSED"
        row = ROUTING_WIRE.loads(ModelRoutes, json.dumps(data).encode())
        assert row.mode == ""
        assert row.profile.saturation == ""
        assert row.profile.settings().saturation == "shadow"
        assert row.replicas[0].state is RouteState.UNSPECIFIED

    def test_no_profile_stays_absent(self):
        row = ModelRoutes("m", "cpu")
        assert "profile" not in ROUTING_WIRE.encode(row)
        assert ROUTING_WIRE.decode(ModelRoutes, {"model": "m"}).profile is None


def test_a_snapshot_finds_a_row_by_model_and_mode():
    gpu, cpu = _row(), _row(mode="cpu")
    snapshot = RouteTableSnapshot(1, 1, (cpu, gpu))
    assert snapshot.routes("qwen3-4b", "gpu") is gpu
    assert snapshot.routes("qwen3-4b", "cpu") is cpu
    assert snapshot.routes("other", "gpu") is None
