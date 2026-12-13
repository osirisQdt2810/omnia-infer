"""What a child process printed: its run log, and the lines that say why it failed.

    FailureOutput   the output cut down to the lines that say why, masked
    RunLog          one model's log file: what each of its runs printed

A server that exits while it starts usually says why in its last lines: a library the loader
could not find (``version `GLIBC_2.38' not found``), a CUDA error, a model file it cannot read.
:class:`FailureOutput` keeps those lines, so a failure reports them instead of only an exit code.

Its lines reach every token holder (a 502, a setup job's ``error``), so they are masked first:
anything that looks like a token or a key, and the server user's home folder, which names them.
"""

from __future__ import annotations

import contextlib
import re
import time
from pathlib import Path
from typing import IO, Iterator

#: Words that mark a line as saying what went wrong.
_TELLING = re.compile(
    r"error|not found|no such file|cannot|can't|could not|couldn't|failed|failure|fatal|"
    r"abort|exception|traceback|undefined symbol|segmentation|out of memory|denied|invalid|"
    r"illegal instruction|killed|GLIBC", re.IGNORECASE)
#: How the dynamic loader says a library is older than a program needs.
_TOO_OLD_RUNTIME = re.compile(r"GLIBC(XX)?_[0-9.]+'? not found")
#: How PyTorch, CUDA, vLLM and Metal (MLX, 0.20) say the GPU had too little memory to start or
#: run a model.
_OUT_OF_DEVICE_MEMORY = re.compile(
    r"CUDA out of memory|HIP out of memory|OutOfMemoryError|CUDA error: out of memory|"
    r"cudaErrorMemoryAllocation|less than desired GPU memory utilization|"
    r"No available memory for the cache blocks|kIOGPUCommandBufferCallbackErrorOutOfMemory|"
    r"Insufficient Memory|\[metal::malloc\] Attempting to allocate", re.IGNORECASE)
#: What a token or a key looks like: ours, Hugging Face's, OpenAI's, a bearer header, a key=value
#: pair.
_SECRETS = (
    (re.compile(r"(?i)\bbearer\s+\S+"), "Bearer ***"),
    (re.compile(r"(?i)\b(token|api[_-]?key|key|secret|password)(\s*[=:]\s*)\S+"), r"\1\2***"),
    (re.compile(r"\b(?:omnia|sk|hf)[-_][A-Za-z0-9_-]{16,}"), "***"),
)
#: A long run of token characters: masked when it mixes upper case, lower case and digits, as a
#: random token does, and a file name or a digest does not.
_LONG_RUN = re.compile(r"[A-Za-z0-9_-]{32,}")
#: How much of a long log is read: the end, where a failure is.
_TAIL_BYTES = 64 * 1024
_LINE_CHARS = 300


class FailureOutput:
    """The output of a process that failed: its telling lines, masked."""

    def __init__(self, text: str, home: str | None = None) -> None:
        self.text = text
        #: The folder to show as ``~``: the server user's home, which names them.
        self.home = str(Path.home()) if home is None else home

    @classmethod
    def from_log(cls, path: Path, offset: int = 0) -> FailureOutput:
        """What a log file holds from ``offset`` on (its last 64 KB at most); empty if it
        cannot be read."""
        try:
            with open(path, "rb") as log:
                size = log.seek(0, 2)
                log.seek(max(offset, size - _TAIL_BYTES))
                return cls(log.read().decode("utf-8", errors="replace"))
        except OSError:
            return cls("")

    @property
    def runtime_too_old(self) -> bool:
        """Whether the loader said this machine's glibc or libstdc++ is older than needed."""
        return bool(_TOO_OLD_RUNTIME.search(self.text))

    @property
    def out_of_device_memory(self) -> bool:
        """Whether the process said the GPU ran out of memory (PyTorch's ``OutOfMemoryError``,
        CUDA's own error, or vLLM's refusal of the memory it found free)."""
        return bool(_OUT_OF_DEVICE_MEMORY.search(self.text))

    def lines(self, limit: int = 4) -> list[str]:
        """The last ``limit`` lines that say what went wrong, or, when none does, the last
        ``limit`` lines; each masked and cut to a readable length."""
        lines = [line.strip() for line in self.text.splitlines() if line.strip()]
        telling = [line for line in lines if _TELLING.search(line)] or lines
        return [self.mask(line)[:_LINE_CHARS] for line in dict.fromkeys(telling[-limit:])]

    def summary(self, limit: int = 4) -> str:
        """:meth:`lines` on one line, or "" when there were none."""
        return " | ".join(self.lines(limit))

    def mask(self, line: str) -> str:
        if self.home and self.home not in ("/", "."):
            line = line.replace(self.home, "~")
        for pattern, replacement in _SECRETS:
            line = pattern.sub(replacement, line)
        return _LONG_RUN.sub(_random_looking, line)


def _random_looking(match: re.Match[str]) -> str:
    run = match.group(0)
    mixed = (any(c.isupper() for c in run) and any(c.islower() for c in run)
             and any(c.isdigit() for c in run))
    return "***" if mixed else run


class RunLog:
    """``<logs>/<model id>.log``: each run appends under a header of its own, and a start that
    failed reports its own lines, not an earlier run's."""

    def __init__(self, folder: Path, model_id: str) -> None:
        self.path = Path(folder) / f"{model_id}.log"
        self.model_id = model_id
        #: Where this run's lines start in the file.
        self._offset = 0

    @contextlib.contextmanager
    def run(self, device_id: str) -> Iterator[IO[bytes]]:
        """The log, opened for a new run on ``device_id``, its header written.

        The child gets its own copy of the descriptor; the parent's is closed when this ends,
        rather than left to the garbage collector.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "ab", buffering=0) as log:
            log.write(f"\n=== {self.model_id} on {device_id} at {time.strftime('%F %T')} ===\n"
                      .encode())
            self._offset = log.tell()
            yield log

    def failure(self) -> FailureOutput:
        """What this run printed, from its header on."""
        return FailureOutput.from_log(self.path, self._offset)

    def failure_summary(self) -> str:
        """The last lines of this run that say why it failed (masked); "" when none do."""
        return self.failure().summary()
