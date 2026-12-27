"""diffusers takes no part in placement's bounded offload: its CPU offload is all-or-nothing (and
the Metal worker ignores it), so no ``share`` of its weights can be promised to stay in RAM."""

from __future__ import annotations

from omnia_infer.core.contracts.engine.launch import ServedModel
from omnia_infer.engines.image.backends.diffusers.engine import DiffusersEngine


def test_a_catalog_shaped_model_is_not_offered_bounded_offload():
    model = ServedModel(id="sdxl-turbo", kind="image", mode="gpu", required_mib=9000,
                        options={"model": "/weights/sdxl", "offline": True})
    assert DiffusersEngine().can_offload(model) is False


def test_an_explicit_cpu_offload_option_does_not_make_it_offloadable():
    model = ServedModel(id="sdxl-turbo", kind="image", mode="gpu", required_mib=9000,
                        options={"model": "/weights/sdxl", "cpu_offload": False})
    assert DiffusersEngine().can_offload(model) is False
