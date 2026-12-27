"""``omnia_infer.envs``: knobs read lazily at every access; an unset or malformed value is the
default and never raises; stdlib only, so every layer may import it."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

from omnia_infer import envs

#: Accepted until the next major version, and read by nothing any more (``envs.py`` says why).
RETIRED = {"OMNIA_INFER_VAD_DETECTOR"}


def test_a_knob_is_read_at_every_access(monkeypatch):
    monkeypatch.delenv("OMNIA_INFER_KV_KEYS", raising=False)
    assert envs.OMNIA_INFER_KV_KEYS == "auto"
    monkeypatch.setenv("OMNIA_INFER_KV_KEYS", "rust")
    assert envs.OMNIA_INFER_KV_KEYS == "rust"
    monkeypatch.setenv("OMNIA_INFER_KV_KEYS", " Python ")
    assert envs.OMNIA_INFER_KV_KEYS == "python"


@pytest.mark.parametrize("value", ["", "native", "1", "rust,python"])
def test_a_malformed_value_is_the_default(monkeypatch, value):
    monkeypatch.setenv("OMNIA_INFER_KV_KEYS", value)
    assert envs.OMNIA_INFER_KV_KEYS == "auto"


def test_an_unknown_name_is_an_attribute_error_and_dir_lists_the_knobs():
    with pytest.raises(AttributeError):
        envs.OMNIA_INFER_NOT_A_KNOB  # noqa: B018
    assert "OMNIA_INFER_KV_KEYS" in dir(envs)


def test_it_imports_only_the_stdlib():
    tree = ast.parse(Path(envs.__file__).read_text(encoding="utf-8"))
    names = {alias.name.split(".")[0] for node in ast.walk(tree)
             if isinstance(node, ast.Import) for alias in node.names}
    names |= {node.module.split(".")[0] for node in ast.walk(tree)
              if isinstance(node, ast.ImportFrom) and node.module}
    assert names <= set(sys.stdlib_module_names) | {"__future__"}


def test_the_gateway_worker_is_read_at_every_access(monkeypatch):
    monkeypatch.delenv("OMNIA_INFER_GATEWAY_WORKER", raising=False)
    assert envs.OMNIA_INFER_GATEWAY_WORKER == ""
    monkeypatch.setenv("OMNIA_INFER_GATEWAY_WORKER", "go")
    assert envs.OMNIA_INFER_GATEWAY_WORKER == "go"
    monkeypatch.setenv("OMNIA_INFER_GATEWAY_WORKER", "python")
    assert envs.OMNIA_INFER_GATEWAY_WORKER == "python"


@pytest.mark.parametrize("raw, expected", [
    ("GO", "go"), ("  python\n", "python"), ("rust", ""), ("", ""), ("go go", ""),
])
def test_the_gateway_worker_takes_python_or_go_else_the_config(monkeypatch, raw, expected):
    monkeypatch.setenv("OMNIA_INFER_GATEWAY_WORKER", raw)
    assert expected == envs.OMNIA_INFER_GATEWAY_WORKER


def test_the_artifacts_folder_is_the_value_as_set(monkeypatch):
    monkeypatch.delenv("OMNIA_INFER_ARTIFACTS_DIR", raising=False)
    assert envs.OMNIA_INFER_ARTIFACTS_DIR == ""
    monkeypatch.setenv("OMNIA_INFER_ARTIFACTS_DIR", "/srv/artifacts")
    assert envs.OMNIA_INFER_ARTIFACTS_DIR == "/srv/artifacts"


def test_every_knob_is_listed_and_named_for_the_project():
    assert set(dir(envs)) == set(envs.environment_variables)
    assert all(name.startswith("OMNIA_INFER_") for name in envs.environment_variables)


@pytest.mark.parametrize("raw, expected", [(None, "auto"), ("espeak", "espeak"),
                                           (" CMUdict ", "cmudict"), ("gruut", "auto")])
def test_the_g2p_takes_auto_espeak_or_cmudict(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("OMNIA_INFER_G2P", raising=False)
    else:
        monkeypatch.setenv("OMNIA_INFER_G2P", raw)
    assert expected == envs.OMNIA_INFER_G2P


@pytest.mark.parametrize("raw, expected", [(None, "auto"), ("native", "native"),
                                           (" Redecode ", "redecode"), ("fast", "auto")])
def test_the_streaming_decoder_takes_auto_native_or_redecode(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("OMNIA_INFER_STT_STREAMING", raising=False)
    else:
        monkeypatch.setenv("OMNIA_INFER_STT_STREAMING", raw)
    assert expected == envs.OMNIA_INFER_STT_STREAMING


@pytest.mark.parametrize("raw, expected", [(None, "auto"), ("native", "native"),
                                           (" Model ", "model"), ("tesseract", "auto")])
def test_the_ocr_reader_takes_auto_native_or_model(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("OMNIA_INFER_OCR_READER", raising=False)
    else:
        monkeypatch.setenv("OMNIA_INFER_OCR_READER", raw)
    assert expected == envs.OMNIA_INFER_OCR_READER


@pytest.mark.parametrize("raw, expected", [(None, "auto"), ("silero", "silero"),
                                           (" Silero ", "silero"), ("other", "auto")])
def test_the_voice_detector_takes_auto_or_a_detector(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("OMNIA_INFER_VAD_DETECTOR", raising=False)
    else:
        monkeypatch.setenv("OMNIA_INFER_VAD_DETECTOR", raw)
    assert expected == envs.OMNIA_INFER_VAD_DETECTOR


def test_every_knob_is_read_somewhere_or_retired():
    source = Path(envs.__file__).parent
    read = {name for path in source.rglob("*.py") if path != Path(envs.__file__)
            for name in re.findall(r"envs\.(OMNIA_INFER_\w+)", path.read_text(encoding="utf-8"))}
    assert set(envs.environment_variables) - read == RETIRED
