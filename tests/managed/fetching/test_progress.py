"""Progress as JSON lines: thinned, and always ending with the whole file."""

from __future__ import annotations

import io
import json

from omnia_infer.managed.fetching import JsonLines
from tests.managed.fetching.test_fetch import BODY, fetcher, pin


class TestProgress:
    def test_progress_is_json_lines_ending_with_the_whole_file(self, tmp_path):
        out = io.StringIO()
        lines = JsonLines(out, every=0.0)
        fetcher().fetch(pin(), tmp_path / "m.gguf", lines.downloading("m.gguf"))
        lines.emit("ready", path="m.gguf")
        events = [json.loads(line) for line in out.getvalue().splitlines()]
        assert events[-2] == {"event": "download", "name": "m.gguf", "done": len(BODY),
                              "total": len(BODY)}
        assert events[-1] == {"event": "ready", "path": "m.gguf"}
        assert [e["done"] for e in events[:-1]] == sorted(e["done"] for e in events[:-1])

    def test_progress_is_thinned_but_always_ends(self, tmp_path):
        out = io.StringIO()
        fetcher().fetch(pin(), tmp_path / "m.gguf", JsonLines(out, every=3600).downloading("m"))
        events = [json.loads(line) for line in out.getvalue().splitlines()]
        assert events[-1]["done"] == len(BODY) and len(events) <= 2
