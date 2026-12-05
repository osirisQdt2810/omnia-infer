"""``omnia-infer init``: write a managed home's config, a mode and the models chosen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from omnia_infer.cli.commands.command import Command
from omnia_infer.config import AppConfig, ConfigError, resolve_home


class InitCommand(Command):
    """Writes the home's config. What is given replaces what the home had; what is left out is
    kept (an existing home's mode, models and llama-server), so re-running it on a home only
    picks fresh engine ports. A new home needs ``--mode``.

    ``--llamacpp-binary PATH`` runs every llama.cpp model on that llama-server instead of a
    prebuilt build, once its ``--version`` runs here; ``""`` goes back to the prebuilt build."""

    name = "init"
    help = "write a managed home's config: a mode and the models chosen"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--mode", choices=("cpu", "gpu"),
                            help="needed for a new home; an existing one keeps its mode")
        parser.add_argument("--text", "--model", dest="text",
                            help="a pinned text model id (see capabilities); \"\" for none")
        parser.add_argument("--stt", action="append",
                            help="a pinned speech model id; repeat for several, \"\" for none")
        parser.add_argument("--shared", action=argparse.BooleanOptionalAction, default=None,
                            help="a server other people share: models take turns on one device")
        parser.add_argument("--port", type=int,
                            help="the gateway's port (default: kept, or free)")
        parser.add_argument("--llamacpp-binary", metavar="PATH",
                            help="run llama.cpp models on this llama-server (one you built) "
                                 "instead of a prebuilt build; kept by later runs, \"\" for the "
                                 "prebuilt build")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.managed import Capabilities, ManagedHome, ManagedInit, Selection
        from omnia_infer.managed.llama_server import llama_server_check

        home = ManagedHome(resolve_home(args.home))
        binary = args.llamacpp_binary
        if binary:
            binary = str(Path(binary).expanduser().absolute())
            # Run once, now, as the operator sets it: a server that cannot start says why (the
            # loader's words) before it is written into the config. Never run again to decide.
            llama_server_check.DEFAULT_CHECK.verify(Path(binary))
        capabilities = Capabilities.here(home, llamacpp_binary=binary)
        init = ManagedInit(capabilities)
        before = init.selection_of(home)
        mode = args.mode or (before.mode if before else "")
        if not mode:
            raise ConfigError(f"{home.config_file} does not exist yet: pass --mode cpu|gpu")
        text = args.text if args.text is not None else (before.text if before else "")
        stt = tuple(args.stt) if args.stt is not None else (before.stt if before else ())
        selection = Selection(mode, text, tuple(s for s in stt if s))
        path = init.write(home, selection, args.port, shared=args.shared)
        config = AppConfig.load(path, home=home.root)
        ports = {spec.id: spec.port for spec in config.models}
        support = capabilities.support(mode)
        server = capabilities.llama_server(mode, support)
        print(json.dumps({"event": "ready", "config": str(path), "mode": mode,
                          "backend": support.backend, "text": selection.text,
                          "stt": list(selection.stt), "shared": bool(config.managed.shared),
                          "port": config.server.port, "engine_ports": ports,
                          "llamacpp": server.to_dict(capabilities.engine_ready(support))
                          if server else None,
                          # 0.3's names for the text model and its port.
                          "model": selection.text, "engine_port": ports.get(selection.text)}))
        return 0
