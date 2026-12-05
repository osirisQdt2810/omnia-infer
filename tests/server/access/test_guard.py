"""The guard: reading the presented token from whichever header the client used."""

from __future__ import annotations

import pytest

from omnia_infer.server.access import AccessGuard


class TestReadingTheHeader:
    @pytest.mark.parametrize(
        "header", ["Bearer abc123", "bearer abc123", "  Bearer   abc123  "]
    )
    def test_it_reads_the_openai_style_header(self, header):
        """What Omnia's `openai_compatible` provider already sends for its api_key.

        That is the whole reason this shape was chosen: authentication with no add-on changes.
        """
        assert AccessGuard.presented_key(header, None) == "abc123"

    def test_it_also_accepts_x_api_key_for_curl(self):
        assert AccessGuard.presented_key(None, "abc123") == "abc123"

    @pytest.mark.parametrize("header", [None, "", "Basic abc123", "Bearer", "Bearer   "])
    def test_anything_else_presents_nothing(self, header):
        assert AccessGuard.presented_key(header, None) == ""

