"""One model's log file: what each of its runs printed."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import IO, Iterator

from omnia_infer.serving.process.failure_output import FailureOutput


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

    def failure_summary(self) -> str:
        """The last lines of this run that say why it failed (masked); "" when none do."""
        return FailureOutput.from_log(self.path, self._offset).summary()
