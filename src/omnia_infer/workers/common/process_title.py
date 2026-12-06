"""Run an engine under a neutral process title (ported from 0.5's ``workers/titled.py``).

The box is shared, and every user on it can read every process's command line (``ps``, and the
process column of ``nvidia-smi``). ``setproctitle`` rewrites the visible command line in place;
Windows has no command line to rewrite, and the package is not installed there, so the engine
then runs untitled.
"""

from __future__ import annotations

try:
    from setproctitle import setproctitle
except ImportError:  # Windows: not installed there
    setproctitle = None


def retitle(title: str) -> None:
    if setproctitle is not None:
        setproctitle(title)
