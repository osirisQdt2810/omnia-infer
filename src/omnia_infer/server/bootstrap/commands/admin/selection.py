"""``omnia-infer selection``: show or change what this server serves, over the SAME
``SelectionService`` ``PUT /admin/selection`` uses (D7: refuses an unprepared model, never
installs one).

``set`` never loads what it picks: this CLI process has no supervisor to keep a warmed worker
alive or clean it up once the command exits, and a running gateway (if any) has its own,
separate ``ModelManager`` this process never touches — only ``restart`` (or ``PUT /admin/
selection`` against the live gateway) actually serves a new pick."""

from __future__ import annotations

import argparse
import asyncio

from omnia_infer.server.bootstrap.commands.admin.home_write import JobWait, WriteLock
from omnia_infer.server.bootstrap.commands.base import Command, Failure


class SelectionCommand(Command):
    name = "selection"
    help = "show or change what this server serves"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        # --home (and --models-dir) either side of the action (home_parent's docstring)
        homed = [self.home_parent(), self.models_dir_parent()]
        sub = parser.add_subparsers(dest="action", required=True)
        sub.add_parser("show", parents=homed)

        put = sub.add_parser("set", parents=homed)
        put.add_argument("--text", help="<model>:<cpu|gpu>")
        put.add_argument("--stt", action="append", default=[], help="<model>:<cpu|gpu>")
        put.add_argument("--image", help="<model>:<cpu|gpu>")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.core.home import resolve_home
        from omnia_infer.server.bootstrap.container import Container

        container = Container(resolve_home(args.home), models_dir=args.models_dir)
        if args.action == "show":
            return self._show(container)
        return asyncio.run(self._set(container, args))

    @staticmethod
    def _show(container) -> int:
        selection = container.selection_service.current()
        for kind, choice in (("text", selection.text), ("image", selection.image)):
            if choice is not None:
                print(f"{kind:5} {choice.model} ({choice.mode})")
        for choice in selection.stt:
            print(f"stt   {choice.model} ({choice.mode})")
        return 0

    async def _set(self, container, args: argparse.Namespace) -> int:
        from omnia_infer.client.schemas.admin.selection import SelectionUpdate
        from omnia_infer.core.errors import InferFailure
        from omnia_infer.core.home import HomeInUse

        try:
            update = SelectionUpdate(
                text=self._choice(args.text), stt=tuple(self._choice(c) for c in args.stt),
                image=self._choice(args.image), load=False)
        except ValueError as exc:
            return Failure.usage(str(exc)).report()
        try:
            with WriteLock(container.home.gateway_lock_file).held():
                job = container.selection_service.update(update, container.environment)
                done = await JobWait(container.job_board).run(job)
        except HomeInUse as exc:
            return Failure(str(exc), code="home_in_use").report()
        except InferFailure as exc:
            return Failure(exc.message, code=exc.code).report()
        if done.state == "failed":
            return Failure(done.message or "the selection failed",
                          code=done.error_code or "failed").report()
        print(f"selection: {done.state}")
        if done.state == "done":
            print("restart the service for this selection to take effect")
        return 0 if done.state == "done" else 1

    @staticmethod
    def _choice(raw):
        if not raw:
            return None
        from omnia_infer.client.schemas.admin.selection import ModelChoice

        model, sep, mode = raw.rpartition(":")
        if not sep or mode not in ("cpu", "gpu"):
            raise ValueError(f"{raw!r} must be <model>:<cpu|gpu>")
        return ModelChoice(model, mode)
