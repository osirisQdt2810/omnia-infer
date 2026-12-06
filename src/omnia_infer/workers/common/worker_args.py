"""``WorkerArgs``: the flags every worker's ``main()`` takes, parsed once."""

from __future__ import annotations

import argparse
import dataclasses


@dataclasses.dataclass(frozen=True)
class WorkerArgs:
    host: str
    port: int
    exit_with_parent: bool
    idle_exit_seconds: float

    @classmethod
    def parser(cls, description: str) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, required=True)
        parser.add_argument("--exit-with-parent", action="store_true",
                           help="exit once the parent's never-written stdin pipe closes")
        parser.add_argument("--idle-exit", type=float, default=0.0, dest="idle_exit_seconds",
                           help="exit after this many idle seconds (0: never)")
        return parser

    @classmethod
    def from_namespace(cls, namespace: argparse.Namespace) -> "WorkerArgs":
        return cls(namespace.host, namespace.port, namespace.exit_with_parent,
                   namespace.idle_exit_seconds)
