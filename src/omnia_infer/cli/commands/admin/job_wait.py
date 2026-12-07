"""``JobWait``: run a long-lived service call (prepare, fetch, remove, a selection) to its end,
printing progress — a server-side CLI has no card to poll ``GET /admin/jobs/{id}`` for it."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from omnia_infer.server.services.jobs import Job, JobBoard

#: How often to check on a running job.
POLL_SECONDS = 0.2


class JobWait:
    def __init__(self, job_board: "JobBoard") -> None:
        self.job_board = job_board

    async def run(self, job: "Job") -> "Job":
        """``job`` once it is ``done``/``failed``/``cancelled``, printing its percent as it
        changes."""
        last_percent = -1
        while True:
            current = self.job_board.get(job.id) or job
            if current.percent != last_percent:
                print(f"\r{current.kind} {current.target or ''}: {round(current.percent)}%",
                     end="", flush=True)
                last_percent = current.percent
            if current.state in ("done", "failed", "cancelled"):
                print()
                return current
            await asyncio.sleep(POLL_SECONDS)
