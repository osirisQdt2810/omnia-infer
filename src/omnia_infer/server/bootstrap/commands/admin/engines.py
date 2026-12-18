"""``omnia-infer engines``: read-only diagnostics — what each engine can run here, and whether
its environment is installed (D6: never shown to the learner; an operator's own tool)."""

from __future__ import annotations

import argparse

from omnia_infer.server.bootstrap.commands.subcommand import Command


class EnginesCommand(Command):
    name = "engines"
    help = "what each engine can run here, and whether it is installed"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        pass

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.core.home import resolve_home
        from omnia_infer.server.bootstrap.container import Container

        container = Container(resolve_home(args.home))
        for info in container.engine_service.list(container.environment):
            print(f"{info.name} ({info.label})")
            for mode, support in info.modes.items():
                state = "installed" if support.installed else (
                    "supported" if support.supported else f"not supported: {support.reason}")
                print(f"  {mode:4} {state}")
        return 0
