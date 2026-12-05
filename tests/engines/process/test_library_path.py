"""Putting folders first where this operating system looks for shared libraries."""

from __future__ import annotations

import os

from omnia_infer.engines.process import LibraryPath


def test_folders_go_first_and_what_was_there_stays_after():
    name = LibraryPath.variable()
    env = LibraryPath.prepend({name: "old"}, ["/a", "", "/b"])
    assert env[name] == os.pathsep.join(["/a", "/b", "old"])


def test_no_folder_leaves_the_environment_as_it_was():
    assert LibraryPath.prepend({"X": "1"}, ["", None]) == {"X": "1"}
