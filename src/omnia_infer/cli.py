"""``omnia-infer`` — serve models, manage tokens, and inspect what this machine can run.

    omnia-infer serve   -c configs/<name>.toml
    omnia-infer token   issue <name> [--admin] | list | revoke <name>   [-c configs/<name>.toml]
    omnia-infer devices [--probe auto|nvidia|rocm|apple|cpu|vulkan]
    omnia-infer models  -c configs/<name>.toml
    omnia-infer capabilities [--json]

A managed install (set up and run on someone's behalf, by Omnia say) lives in one home folder.
It may start with no model at all, and have its models and mode chosen later over HTTP (the
setup API, with an admin token) or here:

    omnia-infer init --home H [--mode cpu|gpu] [--text <id>] [--stt <id>]... [--shared] [--port P]
                     [--llamacpp-binary PATH]
    omnia-infer engines fetch llamacpp --home H --backend cpu|metal|cuda|vulkan
    omnia-infer engines fetch cuda-libs --home H
    omnia-infer models fetch <id> --home H
    omnia-infer token adopt <name> --home H --stdin [--admin]
    omnia-infer serve --home H [--exit-with-stdin]

The config can also come from ``OMNIA_INFER_CONFIG`` (0.3's ``OMNIA_LLM_CONFIG`` is still read),
and is the home's own ``config.toml`` when nothing names one. Every command but ``devices`` takes
``--home H`` (or ``OMNIA_INFER_HOME``, 0.3's ``OMNIA_LLM_HOME``): the folder relative paths,
tokens, logs and downloads live under. Without one, a checkout is its own home, as it always was.

A failure says why twice: an English reason on stderr (``omnia-infer: ...``), and one JSON line
on stdout, ``{"event": "error", "code": "...", "message": "..."}``, for a program running the
command (the progress of a fetch is JSON lines on stdout too). The codes: ``usage``, ``config``,
``unknown_model``, ``fetch_failed``, ``disk_full``, ``engine_unusable`` (a llama-server that
cannot run here: a glibc older than the prebuilt build needs, or the loader's own words for one
given with ``--llamacpp-binary``), ``device``, ``token``, ``port_in_use``, ``failed``. Exit codes: 0 done; 1 refused or failed; 2 a usage mistake; 3 ``serve`` found its port
in use.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import threading
from pathlib import Path

from omnia_infer.config import AppConfig, ConfigError, PathsConfig, resolve_home

#: ``serve``'s exit code when something already listens on its port.
PORT_IN_USE = 3
#: The shortest token ``token adopt`` takes: a client generates it, and a short one is guessable.
MIN_ADOPTED_TOKEN = 24
#: ``main``'s exit code for a usage mistake, as argparse's own.
USAGE = 2


def _fail(message: str, *, code: str = "failed", exit_code: int = 1) -> int:
    """Report a failure both ways (see the module docstring); the exit code to return."""
    print(json.dumps({"event": "error", "code": code, "message": message}), flush=True)
    print(f"omnia-infer: {message}", file=sys.stderr, flush=True)
    return exit_code


def _code_of(exc: BaseException) -> str:
    """The error code for an exception a command let out."""
    from omnia_infer.devices import DeviceError
    from omnia_infer.managed import DiskFull, EngineUnusable, FetchError, UnsafeArchive

    if isinstance(exc, DiskFull):
        return "disk_full"
    if isinstance(exc, EngineUnusable):
        return "engine_unusable"
    if isinstance(exc, (FetchError, UnsafeArchive)):
        return "fetch_failed"
    if isinstance(exc, ConfigError):
        return "config"
    if isinstance(exc, DeviceError):
        return "device"
    if isinstance(exc, KeyError):
        return "unknown_model"
    return "failed"


def _message_of(exc: BaseException) -> str:
    """An exception's message: a KeyError's own words, not their repr; the type when empty."""
    message = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
    return str(message) or type(exc).__name__


class _Parser(argparse.ArgumentParser):
    """argparse, whose usage mistakes are also a JSON ``error`` line."""

    def error(self, message: str):  # type: ignore[override]
        print(json.dumps({"event": "error", "code": "usage", "message": message}), flush=True)
        super().error(message)


def _config_env() -> str | None:
    """The config named by the environment: ``OMNIA_INFER_CONFIG``, or 0.3's ``OMNIA_LLM_CONFIG``
    (a deployed unit file's ``EnvironmentFile`` keeps working)."""
    return os.environ.get("OMNIA_INFER_CONFIG") or os.environ.get("OMNIA_LLM_CONFIG")


def _config(path: str | None, home: Path) -> AppConfig:
    chosen = path or _config_env()
    if not chosen and (home / "config.toml").is_file():
        chosen = str(home / "config.toml")  # a managed home's own (omnia-infer init)
    if not chosen:
        found = ", ".join(sorted(p.name for p in (home / "configs").glob("*.toml"))) or "none"
        raise ConfigError(f"no config given: pass -c configs/<name>.toml (available: {found})")
    candidate = Path(chosen)
    if not candidate.is_absolute() and not candidate.is_file():
        candidate = home / chosen
    return AppConfig.load(candidate, home=home)


def _on_hangup(handler) -> object:
    """Take SIGHUP as ``handler`` takes it, where there is one; the previous handler, or None.

    Windows has no SIGHUP: closing a console window ends its programs another way.
    """
    if not hasattr(signal, "SIGHUP"):
        return None
    return signal.signal(signal.SIGHUP, handler)


def _serve_config(args: argparse.Namespace, home: Path) -> AppConfig:
    """The config to serve: with ``--mode``, the managed home's own, which must be for that
    mode (``init`` sets a home up for one mode at a time)."""
    if not args.mode:
        return _config(args.config, home)
    from omnia_infer.managed import ManagedHome

    managed = ManagedHome(home)
    if args.config:
        raise ConfigError("--mode serves the home's own config.toml: leave out -c")
    if not managed.managed:
        raise ConfigError(f"{managed.config_file} does not exist: run "
                          f"`omnia-infer init --home H --mode {args.mode}` first")
    if managed.mode() != args.mode:
        raise ConfigError(f"this home is set up for {managed.mode() or 'no'} mode, not "
                          f"{args.mode}: run `omnia-infer init --mode {args.mode}` first")
    return AppConfig.load(managed.config_file, home=home)


def _port_is_free(host: str, port: int) -> bool:
    """Whether ``host:port`` can be bound, as uvicorn will bind it (SO_REUSEADDR off Windows,
    where it would bind over a listener)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if os.name != "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def _exit_when_stdin_closes(server) -> None:
    """Stop ``server`` gracefully, its models first, once stdin reaches its end.

    How a parent that may die without a word (killed from a task manager) ends the gateway: its
    end of the pipe closes with it, whatever killed it. Without a stdin at all, that is now.
    """
    def watch() -> None:
        try:
            fd = sys.stdin.fileno() if sys.stdin is not None else -1
            while fd >= 0 and os.read(fd, 4096):
                pass
        except (OSError, ValueError):
            pass
        server.should_exit = True

    threading.Thread(target=watch, name="exit-with-stdin", daemon=True).start()


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from omnia_infer.server.app import create_app

    config = _serve_config(args, resolve_home(args.home))
    host, port = args.host or config.server.host, args.port or config.server.port
    if not _port_is_free(host, port):
        return _fail(f"port {port} on {host} is in use; nothing was started",
                     code="port_in_use", exit_code=PORT_IN_USE)
    server = uvicorn.Server(uvicorn.Config(create_app(config), host=host, port=port,
                                           log_level="info"))
    if args.exit_with_stdin:
        _exit_when_stdin_closes(server)
    # Closing the terminal sends SIGHUP, whose default is to die on the spot, without the
    # lifespan shutdown: the models, each in a session of its own, would go on holding their
    # devices. Taken as uvicorn takes SIGTERM, it is a graceful exit that stops them first.
    previous = _on_hangup(server.handle_exit)
    try:
        server.run()
    finally:
        if previous is not None:
            _on_hangup(previous)
    return 0


def _token(args: argparse.Namespace) -> int:
    from omnia_infer.server.access import auth
    from omnia_infer.server.access.tokens import TokenStore

    # Tokens depend only on where state/ is, which every shipped config leaves at its default:
    # a config is needed only by a deployment that moved it.
    home = resolve_home(args.home)
    given = args.config or _config_env()
    paths = _config(given, home).paths if given else PathsConfig.under(home)
    store = TokenStore(paths.tokens_file)
    if args.action == "list":
        rows = store.names()
        for row in rows:
            scopes = ", ".join(row["scopes"]) or "use only"
            print(f"{row['name']:24} issued {row['created']}  [{scopes}]")
        if not rows:
            print("(no tokens)")
        return 0
    if not args.name:
        return _fail(f"token {args.action}: a name is required", code="usage",
                     exit_code=USAGE)
    if args.action == "adopt":
        return _adopt(store, args)
    if args.action == "revoke":
        revoked = store.revoke(args.name)
        # The gateway adopts the old key file at every start: leave it and a restart un-revokes.
        retired = args.name == auth.LEGACY_TOKEN and auth.retire_legacy_key(
            paths.legacy_key_file)
        if revoked or retired:
            print(f"revoked {args.name!r} — effective on the next request")
            return 0
        return _fail(f"no token called {args.name!r}", code="token")
    token = store.issue(args.name, admin=args.admin)
    print(token)
    scope = "an admin token: it may also change the server's models and mode" if args.admin \
        else "it may use the server, not change it (--admin for that)"
    print(f"\nIssued for {args.name!r}, {scope}. Shown this once only — paste it into the "
          "client as the endpoint's API key.", file=sys.stderr)
    return 0


def _adopt(store, args: argparse.Namespace) -> int:
    """Store the hash of a token a client generated, read from stdin and never printed: a token
    on the command line is in every process listing, and in a log it is in every backup."""
    if not args.stdin:
        return _fail("token adopt: the token is read from stdin only: pass --stdin",
                     code="usage", exit_code=USAGE)
    token = sys.stdin.read().strip()
    if len(token) < MIN_ADOPTED_TOKEN or any(c.isspace() for c in token):
        return _fail(f"token adopt: stdin must hold one token of at least {MIN_ADOPTED_TOKEN} "
                     "characters, with no spaces", code="token")
    try:
        # Safe to run twice; the same token under the same name gains --admin's scope.
        store.adopt(args.name, token, admin=args.admin)
    except ValueError as exc:
        return _fail(f"token adopt: {exc}", code="token")
    return 0


def _devices(args: argparse.Namespace) -> int:
    from omnia_infer.devices import detect

    probe = detect(args.probe)
    print(f"probe: {type(probe).registry_name}")
    for device in probe.list_devices():
        state = "free" if device.is_free else "busy"
        print(f"  {device.id:10} {device.name:28} {device.memory_used_mib:>6}/"
              f"{device.memory_total_mib} MiB  {device.utilization_pct:>3}%  {state}")
    return 0


def _models(args: argparse.Namespace) -> int:
    if args.action == "fetch":
        return _models_fetch(args)
    import omnia_infer.platforms  # noqa: F401 - registration
    from omnia_infer.devices import detect
    from omnia_infer.engines import ENGINES

    config = _config(args.config, resolve_home(args.home))
    backend = type(detect(config.devices.probe)).registry_name
    width = max((len(spec.id) for spec in config.models), default=0)
    mistakes = []
    for spec in config.models:
        cls = ENGINES.get(spec.engine)
        # As `serve` will check it: a mistake shows here, not in a service's restart loop.
        wrong = []
        try:
            cls.check_platform(spec, backend)
        except ConfigError as exc:
            wrong.append(f"NOT on {backend}")
            mistakes.append(str(exc))
        try:
            cls.check_options(spec)
        except ConfigError as exc:
            wrong.append("options wrong")
            mistakes.append(str(exc))
        print(f"  {spec.id:{width}} {spec.kind:6} {spec.engine:10} port {spec.port}  "
              f"[{', '.join(wrong) or 'ok'}]")
    if mistakes:
        return _fail("; ".join(mistakes), code="config")
    return 0


def _installer(home: Path):
    from omnia_infer.managed import (
        Installer,
        LlamaCppBuilds,
        ManagedHome,
        ModelCatalog,
        PinnedFetch,
    )

    builds = LlamaCppBuilds()
    return Installer(ManagedHome(home), fetch=PinnedFetch(), host=builds.host(), builds=builds,
                     catalog=ModelCatalog())


def _fetching(fetch) -> int:
    """Run ``fetch(progress)``, reporting as JSON lines; a failure is a JSON ``error`` line and
    exit code 1."""
    from omnia_infer.managed import EngineUnusable, FetchError, JsonLines, UnsafeArchive

    lines = JsonLines()
    try:
        path = fetch(lines.downloading)
    except (FetchError, EngineUnusable, UnsafeArchive, KeyError, OSError) as exc:
        return _fail(_message_of(exc), code=_code_of(exc))
    lines.emit("ready", path=str(path))
    return 0


def _models_fetch(args: argparse.Namespace) -> int:
    if not args.model_id:
        return _fail("models fetch: a model id is required", code="usage", exit_code=USAGE)
    installer = _installer(resolve_home(args.home))
    return _fetching(lambda progress: installer.model(args.model_id, progress))


def _engines(args: argparse.Namespace) -> int:
    installer = _installer(resolve_home(args.home))
    if args.engine == "cuda-libs":
        return _fetching(installer.gpu_libs)
    if not args.backend:
        return _fail("engines fetch llamacpp: --backend cpu|metal|cuda|vulkan is required",
                     code="usage", exit_code=USAGE)
    return _fetching(lambda progress: installer.engine(args.backend, progress))


def _init(args: argparse.Namespace) -> int:
    """Write the home's config. What is given replaces what the home had; what is left out is
    kept (an existing home's mode, models and llama-server), so re-running it on a home only
    picks fresh engine ports. A new home needs ``--mode``.

    ``--llamacpp-binary PATH`` runs every llama.cpp model on that llama-server instead of a
    prebuilt build, once its ``--version`` runs here; ``""`` goes back to the prebuilt build."""
    from omnia_infer.managed import Capabilities, ManagedHome, ManagedInit
    from omnia_infer.managed.init import Selection
    from omnia_infer.managed.llama_server.llama_server_check import DEFAULT_CHECK

    home = ManagedHome(resolve_home(args.home))
    binary = args.llamacpp_binary
    if binary:
        binary = str(Path(binary).expanduser().absolute())
        # Run once, now, as the operator sets it: a server that cannot start says why (the
        # loader's words) before it is written into the config. Never run again to decide.
        DEFAULT_CHECK.verify(Path(binary))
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


def _capabilities(args: argparse.Namespace) -> int:
    from omnia_infer.managed import Capabilities, ManagedHome

    home = ManagedHome(resolve_home(args.home))
    report = Capabilities.here(home).report(current_mode=home.mode() if home.managed else "")
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"omnia-infer {report['version']} on {report['os']} {report['arch']}")
    for mode, state in report["modes"].items():
        if state["supported"]:
            engine = "fetched" if state["engine_ready"] else "not fetched"
            print(f"  {mode}  supported: {state['backend']} (llama.cpp build {engine})")
        else:
            print(f"  {mode}  not supported: {state['reason']} [{state['reason_code']}]")
        for kind in report["kinds"]:
            for model in report["models"][kind][mode]:
                if model["default"]:
                    where = "" if model["runs_on"] == mode else f", runs on the {model['runs_on']}"
                    print(f"       {kind} model: {model['id']} ({model['size_mb']} MB{where})")
    if not report["engines"]["faster_whisper"]["installed"]:
        print("  speech recognition: not installed (the `stt` extra)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(prog="omnia-infer",
                     description="Serve self-hosted models through one token-guarded gateway.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    homed = argparse.ArgumentParser(add_help=False)
    homed.add_argument("--home", help="the folder state, logs and downloads live under "
                                      "(default: $OMNIA_INFER_HOME, or this checkout)")

    serve = sub.add_parser("serve", parents=[homed], help="run the gateway")
    serve.add_argument("-c", "--config")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.add_argument("--mode", choices=("cpu", "gpu"),
                       help="serve the managed home's config, which must be for this mode")
    serve.add_argument("--exit-with-stdin", action="store_true",
                       help="stop gracefully, models first, when stdin reaches its end")
    serve.set_defaults(func=_serve)

    token = sub.add_parser("token", parents=[homed],
                           help="issue, list, revoke or adopt access tokens")
    token.add_argument("action", choices=("issue", "list", "revoke", "adopt"))
    token.add_argument("name", nargs="?")
    token.add_argument("-c", "--config")
    token.add_argument("--stdin", action="store_true",
                       help="adopt: read the token from stdin (the only way it is taken)")
    token.add_argument("--admin", action="store_true",
                       help="issue/adopt: the token may also change the server (PUT /setup)")
    token.set_defaults(func=_token)

    devices = sub.add_parser("devices", help="what this machine can run on")
    devices.add_argument("--probe", default="auto")
    devices.set_defaults(func=_devices)

    models = sub.add_parser("models", parents=[homed],
                            help="the configured models and whether they fit here; "
                                 "`models fetch <id>` downloads a pinned one")
    models.add_argument("action", nargs="?", choices=("fetch",))
    models.add_argument("model_id", nargs="?")
    models.add_argument("-c", "--config")
    models.set_defaults(func=_models)

    engines = sub.add_parser("engines", parents=[homed],
                             help="download a pinned llama.cpp build, or the CUDA libraries "
                                  "speech recognition loads on NVIDIA, into the home")
    engines.add_argument("action", choices=("fetch",))
    engines.add_argument("engine", choices=("llamacpp", "cuda-libs"))
    engines.add_argument("--backend", choices=("cpu", "metal", "cuda", "vulkan"),
                         help="llamacpp: the build's backend")
    engines.set_defaults(func=_engines)

    init = sub.add_parser("init", parents=[homed],
                          help="write a managed home's config: a mode and the models chosen")
    init.add_argument("--mode", choices=("cpu", "gpu"),
                      help="needed for a new home; an existing one keeps its mode")
    init.add_argument("--text", "--model", dest="text",
                      help="a pinned text model id (see capabilities); \"\" for none")
    init.add_argument("--stt", action="append",
                      help="a pinned speech model id; repeat for several, \"\" for none")
    init.add_argument("--shared", action=argparse.BooleanOptionalAction, default=None,
                      help="a server other people share: models take turns on one device")
    init.add_argument("--port", type=int, help="the gateway's port (default: kept, or free)")
    init.add_argument("--llamacpp-binary", metavar="PATH",
                      help="run llama.cpp models on this llama-server (one you built) instead of "
                           "a prebuilt build; kept by later runs, \"\" for the prebuilt build")
    init.set_defaults(func=_init)

    capabilities = sub.add_parser("capabilities", parents=[homed],
                                  help="what this machine can run as a managed install")
    capabilities.add_argument("--json", action="store_true", help="the full report, as JSON")
    capabilities.set_defaults(func=_capabilities)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, KeyError, ValueError, RuntimeError, OSError) as exc:
        return _fail(_message_of(exc), code=_code_of(exc))


if __name__ == "__main__":
    sys.exit(main())
