"""How a setup request is refused, and how a job's last step fails."""

from __future__ import annotations


class SetupRefused(Exception):
    """A setup request that is not started: a stable ``code``, an English message, and the
    HTTP status to answer with."""

    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class LoadFailed(RuntimeError):
    """A chosen model did not start once the config was applied."""
