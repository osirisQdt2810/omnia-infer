"""0.19 (D31): a vLLM pool whose engines stream KV events is keyed by the routing process's own
tokenizer lanes when the ``[kv]`` extra is there and the model's tokenizer files are on this
machine; otherwise by the engine's ``/tokenize`` (``prompts`` None, 0.18's), each said once;
``local_tokenizer = false`` turns it off, and the launch is the same either way."""

from __future__ import annotations

import logging

from omnia_infer.client.schemas.values import Mode
from omnia_infer.inference.catalog import ModelCatalog
from omnia_infer.inference.catalog.offer import BackendResolver, ModelOffer
from omnia_infer.inference.install.state import InstallRecord
from omnia_infer.inference.serving.prompts import PromptKeyer
from omnia_infer.server.services.pool_factory import WorkerPoolFactory
from tests.server.services.test_pool_factory import _env, _home

MODEL = "qwen2.5-14b-instruct"
KV = f'[engines.vllm]\nkv_events = true\n[replicas."{MODEL}"]\nmax = 2\n'


class Lanes:
    lanes = 2

    def __init__(self) -> None:
        self.warmed = []

    def warm(self, files):
        self.warmed.append(files)


def _build(tmp_path, config: str, *, lanes=None, files: bool = True):
    home = _home(tmp_path)
    home.config_file.parent.mkdir(parents=True, exist_ok=True)
    home.config_file.write_text(config, encoding="utf-8")
    spec = ModelCatalog().get(MODEL)
    if files:
        weights = home.model_dir(spec.kind.value, spec.id)
        weights.mkdir(parents=True, exist_ok=True)
        (weights / "tokenizer.json").write_text("{}", encoding="utf-8")
    env = _env("cuda")
    factory = WorkerPoolFactory(home, InstallRecord(tmp_path / "installed.json"), env,
                                tokenizer_pool=lambda: lanes)
    variant = ModelOffer(BackendResolver()).resolve(spec, Mode.GPU, env)
    return factory.build(spec, Mode.GPU, variant).pool


def test_a_kv_pool_with_its_files_and_the_extra_is_keyed_here(tmp_path):
    lanes = Lanes()
    pool = _build(tmp_path, KV, lanes=lanes)
    assert isinstance(pool.prompts, PromptKeyer) and pool.prompts.local
    assert pool.prompts.files.directory.endswith(MODEL) and lanes.warmed == [pool.prompts.files]


def test_without_kv_events_nothing_changes(tmp_path):
    lanes = Lanes()
    for config in ("", f'[replicas."{MODEL}"]\nmax = 2\n', "[engines.vllm]\nkv_events = true\n"):
        assert _build(tmp_path, config, lanes=lanes).prompts is None
    assert lanes.warmed == []


def test_each_reason_for_the_engines_path_is_said(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    assert _build(tmp_path, KV, lanes=None).prompts is None
    assert "install omnia-infer[kv]" in caplog.text
    assert _build(tmp_path / "b", KV, lanes=Lanes(), files=False).prompts is None
    assert "not on this machine" in caplog.text
    off = KV.replace("kv_events = true", "kv_events = true\nlocal_tokenizer = false")
    assert _build(tmp_path / "c", off, lanes=Lanes()).prompts is None
    assert "local_tokenizer = false" in caplog.text


def test_an_override_argument_is_the_engines(tmp_path):
    config = KV.replace("kv_events = true",
                        'kv_events = true\nextra_args = ["--chat-template", "x.jinja"]')
    assert _build(tmp_path, config, lanes=Lanes()).prompts is None


def test_the_launch_is_the_same_either_way(tmp_path):
    from omnia_infer.devices import Device

    device = Device(backend="cuda", index=0, name="cuda", memory_total_mib=24000)
    on = _build(tmp_path / "on", KV, lanes=Lanes())._launch_factory(9000, device)
    off = KV.replace("kv_events = true", "kv_events = true\nlocal_tokenizer = false")
    plain = _build(tmp_path / "off", off, lanes=Lanes())._launch_factory(9000, device)
    strip = [a for a in on.argv if "tcp://" not in a and str(tmp_path) not in a]
    assert strip == [a for a in plain.argv if "tcp://" not in a and str(tmp_path) not in a]
