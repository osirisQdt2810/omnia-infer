"""Reading a multipart form with the standard library, as a transcription request sends one."""

from __future__ import annotations

import httpx
import pytest

from omnia_infer.forms import FormError, MultipartForm, read_capped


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


def _raw(*parts, boundary="XyZ"):
    body = b"".join(b"--" + boundary.encode() + b"\r\n" + head.encode() + b"\r\n\r\n" + payload
                    + b"\r\n" for head, payload in parts)
    return f"multipart/form-data; boundary={boundary}", body + b"--" + boundary.encode() + b"--\r\n"


AUDIO = bytes(range(256)) * 4  # not UTF-8: must come back byte for byte


class TestWhatIsAFile:
    def test_a_file_is_a_part_whose_disposition_names_a_filename(self):
        content_type, body = _raw(
            ('Content-Disposition: form-data; name="file"; filename="a.wav"\r\n'
             "Content-Type: audio/wav", AUDIO),
            ('Content-Disposition: form-data; name="model"', b"whisper-small.en"))
        form = MultipartForm.parse(content_type, body)
        assert form.files == {"file": AUDIO} and form.get("model") == "whisper-small.en"

    def test_a_text_part_with_a_content_type_name_stays_a_field(self):
        """email's get_filename() falls back to Content-Type's name: not a filename."""
        content_type, body = _raw(
            ('Content-Disposition: form-data; name="model"\r\n'
             'Content-Type: text/plain; name="x"', b"whisper-large-v3"))
        form = MultipartForm.parse(content_type, body)
        assert form.get("model") == "whisper-large-v3" and form.files == {}

    def test_an_rfc_2231_name_is_decoded(self):
        content_type, body = _raw(("Content-Disposition: form-data; name*=utf-8''model",
                                   b"whisper-tiny"))
        assert MultipartForm.parse(content_type, body).get("model") == "whisper-tiny"

    def test_fields_only_skips_the_files(self):
        content_type, body = _raw(
            ('Content-Disposition: form-data; name="file"; filename="a.wav"', AUDIO),
            ('Content-Disposition: form-data; name="model"', b"m"))
        form = MultipartForm.parse(content_type, body, fields_only=True)
        assert form.files == {} and form.get("model") == "m"

    @pytest.mark.parametrize("content_type, body", [
        ("multipart/form-data", b"--x\r\n\r\n"),
        ("multipart/form-data; boundary=x", b"no delimiter at all"),
        ("multipart/form-data; boundary=x", b'--x\r\nContent-Disposition: form-data; name="a"'),
    ])
    def test_a_malformed_body_is_refused(self, content_type, body):
        with pytest.raises(FormError):
            MultipartForm.parse(content_type, body)


class _Request:
    def __init__(self, chunks, length=None):
        self.headers = {"content-length": str(length)} if length is not None else {}
        self.chunks = chunks
        self.read = 0

    async def stream(self):
        for chunk in self.chunks:
            self.read += 1
            yield chunk


class TestTheCap:
    async def test_a_declared_length_over_it_reads_nothing(self):
        request = _Request([b"x" * 10], length=11)
        assert await read_capped(request, limit=10) is None and request.read == 0

    async def test_an_undeclared_body_is_read_no_further_than_the_cap(self):
        request = _Request([b"x" * 6, b"x" * 6, b"x" * 6])
        assert await read_capped(request, limit=10) is None and request.read == 2

    async def test_a_body_within_it_is_whole(self):
        assert await read_capped(_Request([b"ab", b"cd"]), limit=10) == b"abcd"


def test_a_payload_holding_the_delimiter_as_a_prefix_is_not_cut_there():
    """Only a delimiter followed by CRLF, -- or white space ends a part (RFC 2046)."""
    payload = b"abc\r\n--XyZZZ\r\n\r\nmore"
    content_type, body = _raw(('Content-Disposition: form-data; name="file"; filename="a.wav"',
                               payload),
                              ('Content-Disposition: form-data; name="model"', b"m"))
    form = MultipartForm.parse(content_type, body)
    assert form.files["file"] == payload and form.get("model") == "m"


def test_a_preamble_is_skipped_and_a_boundary_inside_it_is_not_taken():
    content_type, body = _raw(('Content-Disposition: form-data; name="model"', b"m"))
    form = MultipartForm.parse(content_type, b"preamble mentions --XyZ in passing\r\n" + body)
    assert form.get("model") == "m"
