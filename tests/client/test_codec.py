from __future__ import annotations

import dataclasses
from typing import Optional

from omnia_infer.client.codec import Codec
from omnia_infer.client.schemas.admin.library import DiskUsage, LibraryListing
from omnia_infer.client.schemas.admin.status import ServerStatus
from omnia_infer.client.schemas.openai.chat import ChatCompletion, ChatMessage
from omnia_infer.client.schemas.openai.models import ModelObject
from omnia_infer.client.schemas.values import Mode


def test_decodes_a_nested_dataclass():
    data = {"models": [], "disk": {"weights_mib": 1, "envs_mib": 2, "free_mib": 3}}
    listing = Codec.decode(LibraryListing, data)
    assert listing.disk == DiskUsage(1, 2, 3)
    assert listing.models == () and listing.can_manage is False


def test_unknown_keys_are_ignored():
    data = {"id": "qwen3-4b", "modes": ["gpu"], "from_a_newer_server": 42}
    model = Codec.decode(ModelObject, data)
    assert model == ModelObject("qwen3-4b", modes=("gpu",))


def test_a_missing_key_keeps_the_fields_own_default():
    completion = Codec.decode(ChatCompletion, {"id": "x", "choices": []})
    assert completion.model == "" and completion.object == "chat.completion"


def test_round_trips_through_encode_and_decode():
    original = ChatCompletion(id="x", model="qwen3-4b",
                              choices=(), created=123)
    again = Codec.decode(ChatCompletion, Codec.encode(original))
    assert again == original


def test_encode_turns_an_enum_into_its_value():
    assert Codec.encode(Mode.GPU) == "gpu"


def test_decodes_an_optional_dataclass_field():
    @dataclasses.dataclass(frozen=True)
    class Wrapper:
        choice: Optional[ModelObject] = None

    assert Codec.decode(Wrapper, {"choice": None}).choice is None
    assert Codec.decode(Wrapper, {}).choice is None


def test_decodes_a_mapping_field():
    status = Codec.decode(ServerStatus, {"version": "0.6.0", "gpu": {"models": ["gemma"]}})
    assert status.gpu == {"models": ["gemma"]}


def test_decodes_a_list_of_dataclasses():
    message = Codec.decode(ChatMessage, {"role": "user", "content": "hi"})
    assert message == ChatMessage("user", "hi")


def test_a_models_context_round_trips_and_an_older_server_reads_as_zero():
    model = ModelObject("qwen3-4b", "text", ("cpu", "gpu"), ("gpu",), context_tokens=8192,
                        max_output_tokens=0)
    assert Codec.decode(ModelObject, Codec.encode(model)) == model
    older = Codec.decode(ModelObject, {"id": "qwen3-4b", "kind": "text", "modes": ["gpu"]})
    assert (older.context_tokens, older.max_output_tokens) == (0, 0)


def test_a_models_capabilities_round_trip_and_an_older_server_reads_as_none():
    from omnia_infer.client.schemas.admin.library import LibraryModel
    from omnia_infer.client.schemas.openai.models import ModelObject

    listed = Codec.decode(ModelObject, {"id": "whisper-small.en", "kind": "stt",
                                        "capabilities": ["prompt", "word_timestamps"]})
    assert listed.capabilities == ("prompt", "word_timestamps")
    assert Codec.decode(ModelObject, {"id": "whisper-small.en"}).capabilities == ()
    old = Codec.decode(LibraryModel, {"id": "m", "kind": "stt", "name": "M", "licence": "MIT",
                                      "size_mib": 1, "modes": {}})
    assert old.capabilities == ()
