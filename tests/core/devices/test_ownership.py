"""``ProcessOwners``: whether a GPU's process is this server's own user's; an owner that cannot
be read never is."""

from __future__ import annotations

import os

from omnia_infer.core.devices import HiddenApps, ProcessOwners
from omnia_infer.core.devices.ownership import PosixOwners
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

    def test_only_a_pid_with_no_entry_at_all_is_hidden(self, tmp_path):
        for name in ("1", "42"):
            (tmp_path / name).mkdir()
        owners = PosixOwners(uid=os.getuid() + 1, proc=str(tmp_path))
        assert owners.hidden([42, 43, -1, 0]) == {43}

    def test_without_proc_nothing_is_said_to_be_hidden(self, tmp_path):
        assert PosixOwners(proc=str(tmp_path / "none")).hidden([43]) == frozenset()


class TestHiddenApps:
    """The card's hidden processes that are this server's own models: only what came with them."""

    CARD = "nvidia:0"

    def test_one_that_came_with_our_model_is_ours(self):
        apps = HiddenApps()
        assert apps.ours(self.CARD, frozenset(), running=0, shown=0) == 0
        assert apps.ours(self.CARD, frozenset({900}), running=1, shown=0) == 1

    def test_one_that_was_there_before_never_is(self):
        apps = HiddenApps()
        apps.ours(self.CARD, frozenset({7}), running=0, shown=0)
        assert apps.ours(self.CARD, frozenset({7}), running=1, shown=0) == 0
        assert apps.ours(self.CARD, frozenset({7, 900}), running=1, shown=0) == 1

    def test_more_than_our_models_explain_and_none_is(self):
        """Somebody else came at the same time: which one is ours cannot be told."""
        apps = HiddenApps()
        apps.ours(self.CARD, frozenset(), running=0, shown=0)
        assert apps.ours(self.CARD, frozenset({900, 901}), running=1, shown=0) == 0
        assert apps.ours(self.CARD, frozenset({900, 901}), running=2, shown=0) == 2

    def test_a_model_the_card_shows_as_ours_explains_no_hidden_one(self):
        """The usual machine, and another container's process on the card."""
        apps = HiddenApps()
        apps.ours(self.CARD, frozenset(), running=0, shown=0)
        assert apps.ours(self.CARD, frozenset({900}), running=1, shown=1) == 0

    def test_a_card_first_seen_with_our_model_on_it_is_not_guessed_at(self):
        assert HiddenApps().ours(self.CARD, frozenset({900}), running=1, shown=0) == 0

    def test_it_is_anothers_again_once_our_model_is_gone(self):
        apps = HiddenApps()
        apps.ours(self.CARD, frozenset(), running=0, shown=0)
        assert apps.ours(self.CARD, frozenset({900}), running=1, shown=0) == 1
        assert apps.ours(self.CARD, frozenset({900}), running=0, shown=0) == 0
        assert apps.ours(self.CARD, frozenset({900}), running=1, shown=0) == 0


def test_an_unreadable_pid_counts_as_another_users():
    class Everyone(ProcessOwners):
        def ours(self, pid):
            return True

    assert Everyone().count([10, 11, -1, 0]) == (2, 2)
