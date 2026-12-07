"""``ProcessOwners``: whether a GPU's process is this server's own user's; an owner that cannot
be read never is."""

from __future__ import annotations

import os

from omnia_infer.devices import ProcessOwners
from omnia_infer.devices.ownership import PosixOwners
from tests.helpers import posix_only


def test_this_process_is_ours_on_this_platform():
    """The real reader: ``/proc``'s owner on Linux, the token's user on Windows."""
    owners = ProcessOwners.for_platform()
    if isinstance(owners, PosixOwners) and not os.path.isdir("/proc"):
        assert not owners.ours(os.getpid())  # no /proc (macOS): never ours, never a guess
    else:
        assert owners.ours(os.getpid())


@posix_only
class TestPosix:
    def test_a_process_of_this_uid_is_ours(self, tmp_path):
        (tmp_path / "42").mkdir()
        assert PosixOwners(uid=os.getuid(), proc=str(tmp_path)).ours(42)

    def test_a_process_of_another_uid_is_not(self, tmp_path):
        (tmp_path / "42").mkdir()
        assert not PosixOwners(uid=os.getuid() + 1, proc=str(tmp_path)).ours(42)

    def test_a_process_that_cannot_be_found_is_not(self, tmp_path):
        assert not PosixOwners(uid=os.getuid(), proc=str(tmp_path)).ours(42)


def test_an_unreadable_pid_counts_as_another_users():
    class Everyone(ProcessOwners):
        def ours(self, pid):
            return True

    assert Everyone().count([10, 11, -1, 0]) == (2, 2)
