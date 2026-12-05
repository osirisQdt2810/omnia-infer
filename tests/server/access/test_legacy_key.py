"""The first version's single key."""

from __future__ import annotations

import stat

from omnia_infer.server.access import LegacyKey
from tests.helpers import posix_only


class TestTheFirstVersionsKey:
    def test_a_new_install_has_none(self, tmp_path):
        """Nothing is generated: every token a new install accepts is one somebody issued."""
        path = tmp_path / "api-key.txt"

        assert LegacyKey(path).read() == ""
        assert not path.exists()

    def test_an_existing_one_is_read(self, tmp_path):
        path = tmp_path / "api-key.txt"
        path.write_text("omnia-alreadyhere\n")

        assert LegacyKey(path).read() == "omnia-alreadyhere"

    @posix_only
    def test_a_loose_existing_file_is_tightened(self, tmp_path):
        """On a machine other people share, a world-readable key file is no key at all."""
        path = tmp_path / "api-key.txt"
        path.write_text("omnia-alreadyhere\n")
        path.chmod(0o644)

        LegacyKey(path).read()

        assert not path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO)

    def test_a_blank_file_is_no_key(self, tmp_path):
        # A truncated file must not become an empty key that then matches an empty header.
        path = tmp_path / "api-key.txt"
        path.write_text("   \n")

        assert LegacyKey(path).read() == ""

    def test_retiring_it_deletes_the_file_once(self, tmp_path):
        path = tmp_path / "api-key.txt"
        path.write_text("omnia-alreadyhere\n")

        assert LegacyKey(path).retire() and not path.exists()
        assert not LegacyKey(path).retire()
