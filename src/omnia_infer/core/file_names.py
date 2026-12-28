"""``FileNames``: a text that names files of this machine, told without their folders.

Why something failed is often said in words that are not ours: an exception's, an engine's last
lines, pip's. They name a file with its whole path, and a client may read them. The folders are this
machine's business, and one of them bears its user's name; whoever needs them has the log.

Stdlib only: it is copied into every engine environment too (``WorkerPackage``).
"""

from __future__ import annotations

import os
import re
from typing import Optional

#: Where a path may begin: in the middle of no other, in no web address (``file://`` is none), and
#: with no route of ours.
_BEGINS = r"""(?<![\w.~])(?!/v1/)(?!(?<=[a-z]:)(?<!file:)//)"""
#: A folder's name in quotes: whatever it is.
_QUOTED = r"""(?:(?!\1)[^\\/\n])+[\\/]+"""
#: Without quotes a sentence may follow the path, so a name is one word ...
_WORD = r"""(?:[^\\/\s'"]|(?<=\w)'(?=\w))+(?<!:)[\\/]+"""
#: ... or several where they cannot be that sentence: between backslashes (``\my old models\``);
#: when no further word begins with a small letter (``Application Support/``); and two of them, when
#: the path plainly goes on (``my models/a.bin``). An extension or a comma before a space ends it.
_LETTER = r"""(?:[^\\/\s'":]|(?<=\w)'(?=\w))"""
_AND_MORE = rf"(?:(?!\.[A-Za-z]){_LETTER})+(?<![.,;!?)])[ ]+"
_LAST = rf"{_LETTER}+"
_NOT_SMALL = r"""(?=[^a-z(]|\([^()\s]+\))"""
_WORDS = (rf"(?<=\\)(?:{_AND_MORE}){{1,6}}{_LAST}\\+"
          rf"|{_AND_MORE}(?:{_NOT_SMALL}{_AND_MORE}){{0,5}}{_NOT_SMALL}{_LAST}[\\/]+"
          rf"""|{_AND_MORE}{_LAST}[\\/]+(?=[^\\/\s'"]*(?:[\\/]|\.[A-Za-z]))""")


def _folders(name: str) -> str:
    """A path's folders, each a ``name``: from ``~`` on, or from its drive or first separator."""
    return rf"(?:~[\\/]+(?:{name})*|(?<![\\/])(?:[A-Za-z]:)?[\\/]+(?:{name})+)"


#: What is left out: a path up to the last name in it.
_FOLDERS = re.compile(
    rf"""(?<=(['"]))(?=[^\n]*?\1){_BEGINS}{_folders(_QUOTED)}(?=[^\\/\n'"])"""
    rf"""|{_BEGINS}{_folders(f"{_WORD}|{_WORDS}")}(?=[^\\/\s'"])""")


class FileNames:
    def __init__(self, home: Optional[str] = None) -> None:
        """``home``: the folder told as ``~``; this user's, unless given ("" for none)."""
        names = re.split(r"[\\/]+", os.path.expanduser("~") if home is None else home)
        # Whatever stands before it: a compiler's ``-I`` or a colour code ends in a letter. Only a
        # second separator before its first is left to such a word: it may be a web address's.
        first = "" if names[0] else r"(?:(?<!\w)[\\/])?[\\/]"
        self._home = re.compile(first + r"[\\/]{1,2}".join(map(re.escape, filter(None, names)))
                                + r"(?!\w|[.-]\w)", re.IGNORECASE) if any(names) else None

    def without_folders(self, text: str) -> str:
        """``text``, with each file and folder of this machine in it by its last name."""
        if self._home is not None:
            text = self._home.sub("~", text)
        return _FOLDERS.sub("", text)
