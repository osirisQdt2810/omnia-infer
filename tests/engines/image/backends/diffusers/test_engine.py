"""What the gateway knows of diffusers: what its worker is told, and that it takes no part in
placement's bounded offload: its CPU offload is all-or-nothing (and the Metal worker ignores it), so
no ``share`` of its weights can be promised to stay in RAM."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnia_infer.client.schemas.values import Mode
from omnia_infer.core.contracts.engine.launch import EngineEnv, ServedModel
from omnia_infer.core.devices.base import Device
from omnia_infer.core.errors import ConfigError
from omnia_infer.engines.image.backends.diffusers.engine import DiffusersEngine

CARD = Device("nvidia", 0, "a card", 24576)


def _launch(options, device=CARD):
    model = ServedModel(id="mine", kind="image", mode="gpu", options=options)
    return DiffusersEngine().launch(model, device, EngineEnv(Path("/e"), Path("/models")), 9000)


def _told(launch):
    argv = launch.argv
    return argv[argv.index("--model-dir") + 1], json.loads(argv[argv.index("--setup") + 1])


def test_a_repository_goes_to_the_worker_as_it_was_written_and_may_be_fetched():
    launch = _launch({"model": "stabilityai/sdxl-turbo"})
    assert _told(launch) == ("stabilityai/sdxl-turbo", {"device": "nvidia"})
    assert launch.env == {}


def test_a_catalog_model_is_read_from_its_folder_and_nothing_asks_the_hub():
    launch = _launch(DiffusersEngine().catalog_options(None, Mode.GPU, Path("/models/image/mine")))
    assert _told(launch)[0] == str(Path("/models/image/mine"))
    assert launch.env == {"HF_HUB_CACHE": str(Path("/models/huggingface/hub")),
                          "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def test_the_worker_is_told_what_was_set_and_the_card_it_is_given():
    _, told = _told(_launch({"model": "m", "steps": 30, "guidance": 3, "cpu_offload": False},
                            Device("apple", 0, "Apple", 16384)))
    assert told == {"steps": 30, "guidance": 3.0, "cpu_offload": False, "device": "apple"}


@pytest.mark.parametrize("options, said", [
    ({}, "model"), ({"model": "m", "guidance": "high"}, "option 'guidance' must be a number"),
    ({"model": "m", "device": "cpu"}, r"unknown option\(s\) device")])
def test_an_option_it_cannot_take_is_refused(options, said):
    with pytest.raises(ConfigError, match=said):
        _launch(options)


@pytest.mark.parametrize("options", [{"offline": True}, {"cpu_offload": False}])
def test_no_share_of_its_weights_is_promised_to_stay_in_memory(options):
    model = ServedModel(id="sdxl-turbo", kind="image", mode="gpu", required_mib=9000,
                        options={"model": "/weights/sdxl", **options})
    assert DiffusersEngine().can_offload(model) is False
