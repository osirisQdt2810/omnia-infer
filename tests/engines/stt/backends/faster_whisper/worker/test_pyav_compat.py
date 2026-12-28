"""faster-whisper's ``av.open(..., metadata_errors=...)`` on a PyAV that dropped the keyword
(``PyAvCompat``)."""

from __future__ import annotations

import types

import pytest

from omnia_infer.engines.stt.backends.faster_whisper.worker.pyav_compat import PyAvCompat


class TestPyAvCompat:
    def test_metadata_errors_is_dropped_only_when_pyav_refuses_it(self):
        calls = []

        def strict_open(*args, **kwargs):
            calls.append(kwargs)
            if "metadata_errors" in kwargs:
                raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")
            return "container"

        av = types.SimpleNamespace(open=strict_open)
        PyAvCompat.patch(av)
        PyAvCompat.patch(av)  # idempotent
        assert av.open("a.wav", metadata_errors="ignore") == "container"
        assert calls == [{"metadata_errors": "ignore"}, {}]

    def test_another_type_error_propagates(self):
        def broken(*args, **kwargs):
            raise TypeError("something else")

        av = types.SimpleNamespace(open=broken)
        PyAvCompat.patch(av)
        with pytest.raises(TypeError, match="something else"):
            av.open("a.wav", metadata_errors="ignore")
