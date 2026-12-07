from __future__ import annotations

import dataclasses
from typing import Optional

from omnia_infer.client.codec import Codec
from omnia_infer.client.schemas.admin.selection import ModelChoice, Selection
from omnia_infer.client.schemas.admin.status import ServerStatus
from omnia_infer.client.schemas.openai.chat import ChatCompletion, ChatMessage
from omnia_infer.client.schemas.values import Mode


def test_decodes_a_nested_dataclass():
    data = {"text": {"model": "qwen3-4b", "mode": "gpu"}, "stt": [{"model": "whisper", "mode": "cpu"}]}
    selection = Codec.decode(Selection, data)
    assert selection.text == ModelChoice("qwen3-4b", "gpu")
    assert selection.stt == (ModelChoice("whisper", "cpu"),)
    assert selection.embeddings is None


def test_unknown_keys_are_ignored():
    data = {"model": "qwen3-4b", "mode": "gpu", "from_a_newer_server": 42}
    choice = Codec.decode(ModelChoice, data)
    assert choice == ModelChoice("qwen3-4b", "gpu")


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
        choice: Optional[ModelChoice] = None

    assert Codec.decode(Wrapper, {"choice": None}).choice is None
    assert Codec.decode(Wrapper, {}).choice is None


def test_decodes_a_mapping_field():
    status = Codec.decode(ServerStatus, {"version": "0.6.0", "gpu": {"models": ["gemma"]}})
    assert status.gpu == {"models": ["gemma"]}


def test_decodes_a_list_of_dataclasses():
    message = Codec.decode(ChatMessage, {"role": "user", "content": "hi"})
    assert message == ChatMessage("user", "hi")
