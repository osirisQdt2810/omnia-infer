"""``SpecialSplit`` and ``PrefixStore``: where a prompt is cut, what is cached and found again,
the LRU's two bounds, and the self-check turning splicing off. Pure: no tokenizer needed (the
token ids here are one per character, their offsets exact)."""

from __future__ import annotations

import pytest

from omnia_infer.inference.serving.prompts.segments import PrefixStore, SpecialSplit

SPLIT = SpecialSplit(["<e>", "<s>", "<end>"])


def _chars(text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """One token per character, except each special token whole."""
    ids, offsets, at = [], [], 0
    bounds = set(SPLIT.boundaries(text))
    while at < len(text):
        special = next((s for s in ("<end>", "<e>", "<s>") if text.startswith(s, at)
                        and at + len(s) in bounds), None)
        width = len(special) if special else 1
        ids.append(hash(text[at:at + width]) % 1000)
        offsets.append((at, at + width))
        at += width
    return ids, offsets


@pytest.mark.parametrize("text, cuts", [
    ("", []), ("no special", []), ("a<e>b", [4]), ("<e><s>", [3, 6]), ("x<end>", [6]),
    ("<end>x<e>", [5, 9]), ("a<en>b", []),
])
def test_the_boundaries_are_right_after_each_special_longest_first(text, cuts):
    assert SPLIT.boundaries(text) == cuts


def test_no_special_cuts_nothing():
    assert SpecialSplit([]).boundaries("a<e>b") == []


def _store(**bounds) -> PrefixStore:
    store = PrefixStore("fp", SPLIT)
    for name, value in bounds.items():
        setattr(store, name, value)
    return store


def test_a_stored_prompt_is_found_up_to_its_last_whole_segment():
    store = _store()
    text = "sys<e>user one<e>tail"
    ids, offsets = _chars(text)
    store.store(text, 0, ids, offsets)
    assert len(store) == 2
    found, covered = store.lookup(text)
    assert covered == text.index("tail") and list(found) == ids[:len(found)]
    longer = "sys<e>user one<e>user two<e>"
    found, covered = store.lookup(longer)
    assert covered == len("sys<e>user one<e>")
    rest_ids, rest_offsets = _chars(longer[covered:])
    store.store(longer, covered, rest_ids, rest_offsets)
    assert store.lookup(longer)[1] == len(longer)


def test_a_segment_is_found_only_after_the_same_text():
    store = _store()
    ids, offsets = _chars("a<e>b<e>")
    store.store("a<e>b<e>", 0, ids, offsets)
    assert store.lookup("z<e>b<e>")[1] == 0


def test_tokens_that_do_not_end_at_a_boundary_stop_the_store():
    store = _store()
    store.store("ab<e>cd<e>", 0, [1, 2, 3, 4], [(0, 1), (1, 4), (4, 6), (6, 10)])
    assert store.lookup("ab<e>cd<e>")[1] == 0 and len(store) == 0


def test_the_lru_drops_the_oldest_beyond_its_segments_or_its_tokens():
    store = _store(max_segments=2)
    for word in ("a", "b", "c"):
        ids, offsets = _chars(f"{word}<e>")
        store.store(f"{word}<e>", 0, ids, offsets)
    assert len(store) == 2 and store.lookup("a<e>")[1] == 0 and store.lookup("c<e>")[1] == 4
    store = _store(max_tokens=10)
    for word in ("aaaa", "bbbb", "cccc"):
        ids, offsets = _chars(f"{word}<e>")
        store.store(f"{word}<e>", 0, ids, offsets)
    assert store.tokens <= 10 and store.lookup("cccc<e>")[1] == 7


def test_a_lookup_keeps_what_it_found_young():
    store = _store(max_segments=2)
    for word in ("a", "b"):
        ids, offsets = _chars(f"{word}<e>")
        store.store(f"{word}<e>", 0, ids, offsets)
    store.lookup("a<e>")
    ids, offsets = _chars("c<e>")
    store.store("c<e>", 0, ids, offsets)
    assert store.lookup("a<e>")[1] == 4 and store.lookup("b<e>")[1] == 0


def test_one_failed_check_turns_splicing_off_and_empties_the_store():
    store = _store(verify_first=3)
    ids, offsets = _chars("a<e>")
    store.store("a<e>", 0, ids, offsets)
    assert store.splicing and store.needs_check()
    store.checked(True)
    store.checked(False)
    assert not store.splicing and not store.needs_check() and len(store) == 0
    store.store("a<e>", 0, ids, offsets)
    assert store.lookup("a<e>") == (store.lookup("")[0], 0) and len(store) == 0


def test_checks_stop_after_the_first_few():
    store = _store(verify_first=2)
    store.checked(True)
    store.checked(True)
    assert store.splicing and not store.needs_check()
