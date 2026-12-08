"""``omnia-infer models``: the catalog, and ``prepare``/``fetch``/``remove`` over the SAME
``ModelLibraryService`` the admin API's own ``/admin/models`` uses (D7)."""

from __future__ import annotations

import argparse
import asyncio

from omnia_infer.server.bootstrap.commands.admin.home_write import JobWait, WriteLock
from omnia_infer.server.bootstrap.commands.base import Command, Failure


class ModelsCommand(Command):
    name = "models"
    help = "list, prepare, fetch or remove this server's models"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        # --home (and --models-dir) either side of the action (home_parent's docstring)
        homed = [self.home_parent(), self.models_dir_parent()]
        sub = parser.add_subparsers(dest="action", required=True)

        listing = sub.add_parser("list", parents=homed)
        listing.add_argument("--kind", default="")
        listing.add_argument("--mode", default="")
        listing.add_argument("--all", action="store_true",
                             help="every model, including ones this machine cannot run")

        prepare = sub.add_parser("prepare", parents=homed)
        prepare.add_argument("model_id")
        prepare.add_argument("--mode", action="append", required=True, choices=("cpu", "gpu"))

        fetch = sub.add_parser("fetch", parents=homed)
        fetch.add_argument("model_id")
        fetch.add_argument("--mode", required=True, choices=("cpu", "gpu"))

        remove = sub.add_parser("remove", parents=homed)
        remove.add_argument("model_id")
        remove.add_argument("--mode", choices=("cpu", "gpu"))
        remove.add_argument("--part", default="all", choices=("all", "env", "weights"),
                            help="env is the model's ENGINE env: every model on that engine "
                                 "loses it")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.core.home import resolve_home
        from omnia_infer.server.bootstrap.container import Container

        container = Container(resolve_home(args.home), models_dir=args.models_dir)
        if args.action == "list":
            return self._list(container, args)
        return asyncio.run(self._run_job(container, args))

    def _list(self, container, args: argparse.Namespace) -> int:
        listing = container.library_service.list(container.environment, kind=args.kind,
                                                  mode=args.mode, show_all=args.all)
        for model in listing.models:
            print(f"{model.id}  ({model.kind}, {model.size_mib} MiB)")
            for mode, state in sorted(model.modes.items()):
                flags = ", ".join(f for f, on in (("recommended", state.recommended),
                                                  ("default", state.default)) if on)
                installed = "yes" if state.installed else "no"
                print(f"  {mode:4} {state.availability:10} env={state.env:16} "
                     f"installed={installed:3}" + (f"  [{flags}]" if flags else ""))
        print(f"\ndisk: {listing.disk.weights_mib} MiB weights, {listing.disk.free_mib} MiB free")
        return 0

    async def _run_job(self, container, args: argparse.Namespace) -> int:
        from omnia_infer.core.errors import InferFailure
        from omnia_infer.core.home import HomeInUse

        try:
            with WriteLock(container.home.gateway_lock_file).held():
                if args.action == "prepare":
                    job = container.library_service.prepare(args.model_id, args.mode,
                                                            container.environment)
                elif args.action == "fetch":
                    job = container.library_service.fetch(args.model_id, args.mode,
                                                           container.environment)
                else:
                    job = container.library_service.remove(args.model_id,
                                                            container.environment,
                                                            mode=args.mode, part=args.part)
                done = await JobWait(container.job_board).run(job)
        except HomeInUse as exc:
            return Failure(str(exc), code="home_in_use").report()
        except InferFailure as exc:
            return Failure(exc.message, code=exc.code).report()
        if done.state == "failed":
            return Failure(done.message or "the job failed", code=done.error_code or "failed"
                          ).report()
        print(f"{args.action} {args.model_id}: {done.state}")
        return 0 if done.state == "done" else 1
