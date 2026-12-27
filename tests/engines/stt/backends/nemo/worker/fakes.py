"""A fake ``torch`` (on numpy) and ``nemo`` for the NeMo recogniser's tests: tensors are numpy
arrays behind the few methods the recogniser calls; the model transcribes and streams by
script."""

from __future__ import annotations

import contextlib
import sys
import types

import numpy


class Tensor:
    def __init__(self, array):
        self.array = numpy.asarray(array)

    @property
    def shape(self):
        return self.array.shape

    def unsqueeze(self, axis):
        return Tensor(numpy.expand_dims(self.array, axis))

    def to(self, device):
        return self

    def __getitem__(self, key):
        return Tensor(self.array[key])

    @property
    def device(self):
        return "cuda"

    @property
    def dtype(self):
        return self.array.dtype


class _Encoder:
    def __init__(self):
        self.contexts = []
        self.att_context_size_all = [[70, 13], [70, 6], [70, 1], [70, 0]]
        self.streaming_cfg = types.SimpleNamespace(chunk_size=[9, 16], shift_size=[9, 16],
                                                   pre_encode_cache_size=[0, 9],
                                                   drop_extra_pre_encoded=2)

    def set_default_att_context_size(self, context):
        self.contexts.append(list(context))

    def setup_streaming_params(self):
        pass

    def get_initial_cache_state(self, batch_size=1):
        return ("channel", "time", "length")


class FakeModel:
    device = "cuda"

    def __init__(self):
        self.encoder = _Encoder()
        self.transcribed = []
        self.steps = []

    def eval(self):
        return self

    def preprocessor(self, input_signal, length):
        frames = input_signal.shape[1] // 160 + 1
        return Tensor(numpy.zeros((1, 128, frames), numpy.float32)), length

    def transcribe(self, audio, batch_size, verbose, timestamps):
        self.transcribed.append({"timestamps": timestamps})
        stamps = {"word": [{"word": "how", "start": 0.1, "end": 0.3},
                           {"word": "do", "start": 0.3, "end": 0.5},
                           {"word": "i", "start": 0.5, "end": 0.6}]}
        return [types.SimpleNamespace(text=" how do i ", timestamp=stamps)]

    def conformer_stream_step(self, **kw):
        self.steps.append({"signal": kw["processed_signal"].shape[-1],
                           "drop": kw["drop_extra_pre_encoded"],
                           "previous": kw["previous_hypotheses"]})
        n = len(self.steps)
        return (None, [types.SimpleNamespace(text=f"chunk {n}")], "c", "t", "l", f"h{n}")


class FakeNemo:
    """Installs fake ``torch`` and ``nemo.collections.asr.models`` modules."""

    def __init__(self, monkeypatch):
        self.model = FakeModel()
        self.restored = []
        torch = types.ModuleType("torch")
        torch.device = lambda name: name
        torch.inference_mode = contextlib.nullcontext
        torch.from_numpy = Tensor
        torch.tensor = lambda values, device=None: Tensor(values)
        torch.zeros = lambda shape, device=None, dtype=None: Tensor(numpy.zeros(shape))
        torch.cat = lambda parts, dim=-1: Tensor(numpy.concatenate(
            [p.array for p in parts], axis=dim))
        torch.cuda = types.SimpleNamespace(max_memory_allocated=lambda: 4 * 1024 * 1024 * 1024)
        fake = self

        class ASRModel:
            @staticmethod
            def restore_from(path, map_location):
                fake.restored.append((path, map_location))
                return fake.model

        models = types.ModuleType("nemo.collections.asr.models")
        models.ASRModel = ASRModel
        for name in ("nemo", "nemo.collections", "nemo.collections.asr"):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, "nemo.collections.asr.models", models)
        monkeypatch.setitem(sys.modules, "torch", torch)
