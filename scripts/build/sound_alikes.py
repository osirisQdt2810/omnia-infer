#!/usr/bin/env python3
"""Build the sound-alike table ``GET /v1/audio/neighbours`` reads (1.3): for each English word,
the words that sound like it, the closest and most common first.

    python -m scripts.build.sound_alikes                  # fetch CMUdict, write the table
    python -m scripts.build.sound_alikes --dict cmudict.dict --out /tmp/en.tsv.gz

Two open sources, nothing hand-made:

- **CMUdict** (BSD-2-Clause), the pinned copy the phoneme recognisers fetch (``cmudict/g2p`` in
  the catalog's weights), for every word's pronunciations in ARPAbet.
- **wordfreq** 3.1.1's English list (its data CC BY-SA 4.0; ``pip install wordfreq==3.1.1``, a
  tool-time dependency only), for how common each word is (its Zipf value).

Two words are neighbours when a feature-weighted phoneme edit distance between any of their
pronunciations is at most :data:`MAX_DISTANCE` and above 0 (a homophone is never told apart by
sound). A substitution costs by phonetic features (:class:`PhoneCosts`): voicing alone 0.3
(``S``/``Z``, ``T``/``D``), a nasal's place 0.4 (``M``/``N``), a neighbouring place or a close
manner 0.4, a far one 0.6, two vowels by height, backness, rounding and glide (0.4 at least); an
insertion or deletion 0.5 (``T``, ``D``) to 1.0 (a stressed vowel). So "pounds" (``S`` -> ``Z``
0.3, ``+D`` 0.5) and "pounced" (``+T`` 0.5) are neighbours of "pounce", which a one-phoneme edit
(CLEARPOND's definition) misses. Each word keeps :data:`KEEP` neighbours, ranked by frequency
within closeness tiers (:data:`TIERS`): ranked by frequency alone, a common word that sounds
further off ("point") would push out the close ones ("bounce").

Keys are the dictionary's plain words (letters only) at least :data:`KEY_ZIPF` common;
neighbours only words at least :data:`NEIGHBOUR_ZIPF` common, which a learner and a speech
model know, that can be said as a word (two letters, a vowel among them: not ``lbs``) and are
not offensive (:meth:`SoundAlikeBuilder.offerable`).

The table is one ``word<TAB>neighbour neighbour ...`` line per word, gzip-compressed without a
timestamp, so the same sources give the same bytes; it is shipped under CC BY-SA 4.0
(wordfreq's), with the attribution in ``gateway/api/openai/audio/sound_alikes/data/NOTICE.md``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import re
import sys
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

#: Where the table goes: package data beside the service that reads it.
OUT = (ROOT / "src" / "omnia_infer" / "server" / "services" / "speech" / "data"
       / "sound_alikes_en.tsv.gz")
#: The furthest two neighbours may sound apart.
MAX_DISTANCE = 1.2
#: The most neighbours kept per word.
KEEP = 8
#: How common a word must be to have neighbours listed (Zipf: 1 is once per 100 million words).
KEY_ZIPF = 1.5
#: How common a word must be to be listed as a neighbour.
NEIGHBOUR_ZIPF = 2.5
#: wordfreq's version the table was built with (its list changes between versions).
WORDFREQ = "3.1.1"

_WORD = re.compile(r"^[a-z]+$")
#: A neighbour is a word one says: two letters at least, one of them a vowel (not ``lbs``).
_SAYABLE = re.compile(r"^(?=.*[aeiouy])[a-z]{2,}$")
#: Words never offered as a neighbour: a prompt names its neighbours, and a model biased toward
#: one of these may write it into a learner's transcript. A word starting with one of
#: :data:`OFFENSIVE_STEMS` is out, and one of :data:`OFFENSIVE_WORDS` with an ending of
#: :data:`ENDINGS` (those also start innocent words: "dickens", "grape", "cockpit").
OFFENSIVE_STEMS = ("bullshit", "cunt", "fuck", "nigg", "porn", "shit", "slut", "twat", "wank",
                   "whore")
OFFENSIVE_WORDS = frozenset({"arse", "ass", "bastard", "bitch", "cock", "crap", "damn", "dick",
                             "fag", "piss", "prick", "pussy", "rape", "tit", "tits"})
ENDINGS = ("", "s", "es", "d", "ed", "er", "ers", "ing", "y", "ty", "ies", "ted", "ting")

# --- phonetic features ---------------------------------------------------------------------------
#: Consonants: (place, manner, voiced). Places in order front to back, so that adjacent ones are
#: close.
CONSONANTS: Mapping[str, tuple[str, str, bool]] = {
    "P": ("bilabial", "stop", False), "B": ("bilabial", "stop", True),
    "T": ("alveolar", "stop", False), "D": ("alveolar", "stop", True),
    "K": ("velar", "stop", False), "G": ("velar", "stop", True),
    "CH": ("postalveolar", "affricate", False), "JH": ("postalveolar", "affricate", True),
    "F": ("labiodental", "fricative", False), "V": ("labiodental", "fricative", True),
    "TH": ("dental", "fricative", False), "DH": ("dental", "fricative", True),
    "S": ("alveolar", "fricative", False), "Z": ("alveolar", "fricative", True),
    "SH": ("postalveolar", "fricative", False), "ZH": ("postalveolar", "fricative", True),
    "HH": ("glottal", "fricative", False),
    "M": ("bilabial", "nasal", True), "N": ("alveolar", "nasal", True),
    "NG": ("velar", "nasal", True),
    "L": ("alveolar", "lateral", True), "R": ("postalveolar", "approximant", True),
    "W": ("labiovelar", "glide", True), "Y": ("palatal", "glide", True),
}
PLACES = ("bilabial", "labiodental", "dental", "alveolar", "postalveolar", "palatal", "velar",
          "labiovelar", "glottal")
#: Manner pairs closer than the default (0.8).
CLOSE_MANNERS: Mapping[frozenset[str], float] = {
    frozenset({"stop", "affricate"}): 0.4, frozenset({"fricative", "affricate"}): 0.4,
    frozenset({"stop", "fricative"}): 0.6, frozenset({"lateral", "approximant"}): 0.4,
    frozenset({"approximant", "glide"}): 0.5,
}
#: Vowels: (height 0 low .. 3 high, backness 0 front .. 2 back, rounded, glides, r-coloured).
VOWELS: Mapping[str, tuple[float, float, bool, bool, bool]] = {
    "IY": (3.0, 0.0, False, False, False), "IH": (2.5, 0.3, False, False, False),
    "EY": (2.0, 0.0, False, True, False), "EH": (1.5, 0.0, False, False, False),
    "AE": (0.5, 0.0, False, False, False), "AA": (0.0, 2.0, False, False, False),
    "AO": (1.0, 2.0, True, False, False), "OW": (2.0, 2.0, True, True, False),
    "UH": (2.5, 1.7, True, False, False), "UW": (3.0, 2.0, True, False, False),
    "AH": (1.0, 1.0, False, False, False), "ER": (1.5, 1.0, False, False, True),
    "AW": (0.5, 1.0, False, True, False), "AY": (0.5, 1.0, False, True, False),
    "OY": (1.0, 2.0, True, True, False),
}
#: What inserting or deleting a consonant costs: a ``T``/``D`` (a past tense, a final stop)
#: least, a sibilant or ``HH`` more, a nasal or liquid more again; any other 1.0.
CONSONANT_INDEL: Mapping[str, float] = {
    "T": 0.5, "D": 0.5, "S": 0.7, "Z": 0.7, "HH": 0.7, "N": 0.8, "M": 0.8, "L": 0.8, "R": 0.8,
}
#: The closeness tiers neighbours are ranked by first (a distance up to each bound), then by
#: frequency within a tier: a frequent word that sounds further off never pushes out a close
#: one.
TIERS = (0.5, 0.8, MAX_DISTANCE)


class PhoneCosts:
    """What turning one ARPAbet phone into another costs, and inserting or deleting one.

    A phone is its base symbol with a vowel's stress digit (``AH0``, ``AW1``): substitution
    ignores stress, insertion and deletion do not (an unstressed vowel comes and goes cheaply).
    """

    def substitute(self, a: str, b: str) -> float:
        a, b = a.rstrip("012"), b.rstrip("012")
        if a == b:
            return 0.0
        if a in VOWELS and b in VOWELS:
            return self._vowels(VOWELS[a], VOWELS[b])
        if a in CONSONANTS and b in CONSONANTS:
            return self._consonants(CONSONANTS[a], CONSONANTS[b])
        return 1.0

    @staticmethod
    def indel(phone: str) -> float:
        base = phone.rstrip("012")
        if base in VOWELS:
            return 0.7 if phone.endswith("0") else 1.0
        return CONSONANT_INDEL.get(base, 1.0)

    @staticmethod
    def _consonants(a: tuple[str, str, bool], b: tuple[str, str, bool]) -> float:
        cost = 0.3 if a[2] != b[2] else 0.0
        if a[0] != b[0]:
            near = (abs(PLACES.index(a[0]) - PLACES.index(b[0])) == 1
                    or (a[1] == b[1] == "nasal"))
            cost += 0.4 if near else 0.6
        if a[1] != b[1]:
            cost += CLOSE_MANNERS.get(frozenset({a[1], b[1]}), 0.8)
        return min(round(cost, 2), 1.0)

    @staticmethod
    def _vowels(a: tuple[float, float, bool, bool, bool],
                b: tuple[float, float, bool, bool, bool]) -> float:
        cost = (0.3 * abs(a[0] - b[0]) + 0.3 * abs(a[1] - b[1]) + 0.15 * (a[2] != b[2])
                + 0.3 * (a[3] != b[3]) + 0.3 * (a[4] != b[4]))
        return min(max(round(cost, 2), 0.4), 1.0)


class SoundAlikeBuilder:
    """The neighbour table from a pronouncing dictionary and a word's frequency.

    ``zipf(word)`` is how common a word is (0: unknown). The distance is a weighted Levenshtein
    distance over phones, computed with numpy for one pronunciation against every candidate of
    one length at a time.
    """

    def __init__(self, pronunciations: Mapping[str, list[tuple[str, ...]]],
                 zipf: Callable[[str], float], costs: Optional[PhoneCosts] = None) -> None:
        self.costs = costs or PhoneCosts()
        self.zipf = {word: zipf(word) for word in pronunciations}
        self.pronunciations = {w: p for w, p in pronunciations.items()
                               if self.zipf[w] >= KEY_ZIPF}
        phones = sorted({phone for prons in self.pronunciations.values() for pron in prons
                         for phone in pron})
        self._ids = {phone: index for index, phone in enumerate(phones)}
        self._substitute, self._indel = self._tables(phones)
        self._groups = self._candidates()

    @staticmethod
    def offerable(word: str) -> bool:
        """Whether ``word`` may be offered as a neighbour: sayable, and not offensive."""
        if not _SAYABLE.match(word) or word.startswith(OFFENSIVE_STEMS):
            return False
        return not any(word == stem + ending for stem in OFFENSIVE_WORDS for ending in ENDINGS)

    def table(self, words: Optional[Iterable[str]] = None, jobs: int = 1
              ) -> dict[str, list[str]]:
        """Each word (``words``, else every key) -> its neighbours, best first; with ``jobs``
        above 1, in that many forked processes (the same table, sooner)."""
        ordered = sorted(words if words is not None else self.pronunciations)
        if jobs > 1:
            import multiprocessing

            global _BUILDER
            _BUILDER = self
            chunks = [ordered[i::jobs] for i in range(jobs)]
            with multiprocessing.get_context("fork").Pool(jobs) as pool:
                parts = pool.map(_table_of, chunks)
            return {word: n for part in parts for word, n in sorted(part.items())}
        table: dict[str, list[str]] = {}
        for word in ordered:
            neighbours = self.neighbours(word)
            if neighbours:
                table[word] = neighbours
        return table

    def neighbours(self, word: str) -> list[str]:
        """``word``'s neighbours: within :data:`MAX_DISTANCE` of one of its pronunciations,
        above 0 (a homophone never), by closeness tier and then most frequent first, at most
        :data:`KEEP`."""
        best: dict[str, float] = {}
        homophones: set[str] = set()
        for pronunciation in self.pronunciations.get(word, ()):
            for other, distance in self._close(pronunciation):
                if distance == 0:
                    homophones.add(other)
                elif other != word:
                    best[other] = min(distance, best.get(other, distance))
        ranked = sorted((w for w in best if w not in homophones),
                        key=lambda w: (self.tier(best[w]), -self.zipf[w], best[w], w))
        return ranked[:KEEP]

    @staticmethod
    def tier(distance: float) -> int:
        """The closeness tier of ``distance`` (0: closest), :data:`TIERS`."""
        return next((i for i, bound in enumerate(TIERS) if distance <= bound), len(TIERS))

    def _close(self, pronunciation: tuple[str, ...]) -> list[tuple[str, float]]:
        """Every candidate (word, distance) within :data:`MAX_DISTANCE` of ``pronunciation``."""
        import numpy

        source = [self._ids[p] for p in pronunciation]
        found: list[tuple[str, float]] = []
        for length in range(max(1, len(source) - 2), len(source) + 3):
            group = self._groups.get(length)
            if group is None:
                continue
            words, phones = group
            # row[:, j]: the cost of turning source[:i] into the candidate's first j phones.
            row = numpy.concatenate([numpy.zeros((len(words), 1)),
                                     numpy.cumsum(self._indel[phones], axis=1)], axis=1)
            for phone in source:
                previous, row = row, numpy.empty_like(row)
                row[:, 0] = previous[:, 0] + self._indel[phone]
                for j in range(1, length + 1):
                    row[:, j] = numpy.minimum.reduce([
                        previous[:, j] + self._indel[phone],
                        row[:, j - 1] + self._indel[phones[:, j - 1]],
                        previous[:, j - 1] + self._substitute[phone, phones[:, j - 1]]])
            distances = numpy.round(row[:, length], 2)
            for index in numpy.nonzero(distances <= MAX_DISTANCE)[0]:
                found.append((words[index], float(distances[index])))
        return found

    def _tables(self, phones: list[str]):
        import numpy

        substitute = numpy.array([[self.costs.substitute(a, b) for b in phones] for a in phones])
        indel = numpy.array([self.costs.indel(p) for p in phones])
        return substitute, indel

    def _candidates(self) -> dict[int, tuple[list[str], "object"]]:
        """The neighbour candidates by pronunciation length: their words and phone ids."""
        import numpy

        by_length: dict[int, tuple[list[str], list[list[int]]]] = {}
        for word, prons in self.pronunciations.items():
            if self.zipf[word] < NEIGHBOUR_ZIPF or not self.offerable(word):
                continue
            for pron in prons:
                words, rows = by_length.setdefault(len(pron), ([], []))
                words.append(word)
                rows.append([self._ids[p] for p in pron])
        return {length: (words, numpy.array(rows, dtype=numpy.int64))
                for length, (words, rows) in by_length.items()}


#: The builder a forked worker of :meth:`SoundAlikeBuilder.table` inherits.
_BUILDER: Optional[SoundAlikeBuilder] = None


def _table_of(words: list[str]) -> dict[str, list[str]]:
    assert _BUILDER is not None
    return _BUILDER.table(words)


class CmudictReader:
    """CMUdict's text (``word P H O N E S``, ``word(2) ...`` for another pronunciation, ``#``
    comments) as plain words and their pronunciations."""

    @staticmethod
    def parse(text: str) -> dict[str, list[tuple[str, ...]]]:
        entries: dict[str, list[tuple[str, ...]]] = {}
        for line in text.splitlines():
            fields = line.split("#", 1)[0].split()
            if len(fields) < 2:
                continue
            word = fields[0].split("(", 1)[0].lower()
            if _WORD.match(word):
                entries.setdefault(word, []).append(tuple(fields[1:]))
        return entries


class TableWriter:
    """The table as gzip text, byte for byte the same for the same table."""

    @staticmethod
    def write(table: Mapping[str, list[str]], out: Path) -> str:
        """Write ``table`` to ``out``; its sha256."""
        text = "".join(f"{word}\t{' '.join(neighbours)}\n"
                       for word, neighbours in sorted(table.items()))
        buffer = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0,
                           compresslevel=9) as handle:
            handle.write(text.encode("utf-8"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(buffer.getvalue())
        return hashlib.sha256(buffer.getvalue()).hexdigest()


def _cmudict() -> str:
    """The pinned CMUdict, checked against its digest."""
    from omnia_infer.library.catalog.entries.weights import WEIGHTS

    asset = WEIGHTS["cmudict/g2p"][0]
    with urllib.request.urlopen(asset.url, timeout=60) as response:  # noqa: S310 - pinned URL
        data = response.read()
    if hashlib.sha256(data).hexdigest() != asset.sha256:
        raise SystemExit(f"{asset.url} does not match its pinned sha256")
    return data.decode("utf-8", errors="replace")


def _zipf() -> Callable[[str], float]:
    from importlib import metadata

    try:
        import wordfreq

        version = metadata.version("wordfreq")
    except (ImportError, metadata.PackageNotFoundError):
        raise SystemExit(f"needs wordfreq: pip install wordfreq=={WORDFREQ}") from None
    if version != WORDFREQ:
        raise SystemExit(f"needs wordfreq {WORDFREQ}, not {version}")
    return lambda word: wordfreq.zipf_frequency(word, "en", wordlist="large")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dict", type=Path, help="a CMUdict file (default: fetch the pinned one)")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--jobs", type=int, default=1, help="processes (POSIX: forked)")
    args = parser.parse_args(argv)
    text = args.dict.read_text("utf-8", errors="replace") if args.dict else _cmudict()
    builder = SoundAlikeBuilder(CmudictReader.parse(text), _zipf())
    table = builder.table(jobs=args.jobs)
    digest = TableWriter.write(table, args.out)
    print(f"{len(table)} words -> {args.out} (sha256 {digest})")


if __name__ == "__main__":
    main()
