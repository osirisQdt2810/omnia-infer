"""Reading a multipart form with the standard library, as a transcription request sends one."""

from __future__ import annotations

import httpx
import pytest

from omnia_infer.forms import FormError, MultipartForm


def _encoded(data, files):
    request = httpx.Request("POST", "http://x/", data=data, files=files)
    return request.headers["content-type"], request.read()


def test_fields_files_and_a_repeated_field():
    content_type, body = _encoded(
        {"model": "whisper-small.en", "timestamp_granularities[]": ["word", "segment"]},
        {"file": ("a.wav", b"RIFF....WAVE", "audio/wav")})
    form = MultipartForm.parse(content_type, body)
    assert form.get("model") == "whisper-small.en"
    assert form.all("timestamp_granularities[]") == ["word", "segment"]
    assert form.files == {"file": b"RIFF....WAVE"}
    assert form.get("missing", "dflt") == "dflt" and form.all("missing") == []


def test_a_body_that_is_not_multipart_is_refused():
    with pytest.raises(FormError):
        MultipartForm.parse("application/json", b"{}")
    assert not MultipartForm.is_multipart("application/json")
    assert MultipartForm.is_multipart("multipart/form-data; boundary=x")
