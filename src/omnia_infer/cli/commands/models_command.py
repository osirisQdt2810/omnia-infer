"""``omnia-infer models``: the configured models and whether they fit here; ``models fetch <id>``
downloads a pinned one."""

from __future__ import annotations

import argparse

from omnia_infer.cli.commands.command import Command
from omnia_infer.cli.commands.managed.fetch_report import FetchReport
from omnia_infer.cli.config_source import ConfigSource
from omnia_infer.cli.failure import Failure
from omnia_infer.config import ConfigError, resolve_home


class ModelsCommand(Command):
    """Checks a config's models as ``serve`` will, or fetches one pinned model."""

    name = "models"
    help = ("the configured models and whether they fit here; "
            "`models fetch <id>` downloads a pinned one")

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("action", nargs="?", choices=("fetch",))
        parser.add_argument("model_id", nargs="?")
        parser.add_argument("-c", "--config")

    def run(self, args: argparse.Namespace) -> int:
        if args.action == "fetch":
            return self._fetch(args)
        import omnia_infer.platforms  # noqa: F401 - registration
        from omnia_infer.devices import detect
        from omnia_infer.engines import ENGINES

        config = ConfigSource(resolve_home(args.home)).load(args.config)
        backend = type(detect(config.devices.probe)).registry_name
        width = max((len(spec.id) for spec in config.models), default=0)
        mistakes = []
        for spec in config.models:
            cls = ENGINES.get(spec.engine)
            # As `serve` will check it: a mistake shows here, not in a service's restart loop.
            wrong = []
            placed_by = spec.probe or backend  # a model may name its own probe (the CPU's)
            try:
                cls.check_platform(spec, placed_by)
            except ConfigError as exc:
                wrong.append(f"NOT on {placed_by}")
                mistakes.append(str(exc))
            try:
                cls.check_options(spec)
            except ConfigError as exc:
                wrong.append("options wrong")
                mistakes.append(str(exc))
            print(f"  {spec.id:{width}} {spec.kind:6} {spec.engine:10} port {spec.port}  "
                  f"[{', '.join(wrong) or 'ok'}]")
        if mistakes:
            return Failure("; ".join(mistakes), code="config").report()
        return 0

    @staticmethod
    def _fetch(args: argparse.Namespace) -> int:
        if not args.model_id:
            return Failure.usage("models fetch: a model id is required").report()
        installer = FetchReport.installer(args.home)
        return FetchReport().run(lambda progress: installer.model(args.model_id, progress))
