"""``omnia-llm`` — serve models, manage tokens, and inspect what this machine can run.

    omnia-llm serve   -c configs/<name>.toml
    omnia-llm token   issue <name> | list | revoke <name>   [-c configs/<name>.toml]
    omnia-llm devices [--probe auto|nvidia|rocm|apple|cpu|vulkan]
    omnia-llm models  -c configs/<name>.toml
    omnia-llm capabilities [--json]

The config can also come from ``OMNIA_LLM_CONFIG``. Every command but ``devices`` takes
``--home H`` (or ``OMNIA_LLM_HOME``): the folder relative paths, tokens, logs and downloads live
under. Without one, a checkout is its own home, as it always was.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path

from omnia_llm.config import AppConfig, ConfigError, PathsConfig, resolve_home


def _config(path: str | None, home: Path) -> AppConfig:
    chosen = path or os.environ.get("OMNIA_LLM_CONFIG")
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


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from omnia_llm.server.app import create_app

    config = _config(args.config, resolve_home(args.home))
    server = uvicorn.Server(uvicorn.Config(create_app(config), host=args.host or config.server.host,
                                           port=args.port or config.server.port, log_level="info"))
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
    from omnia_llm.server import auth
    from omnia_llm.server.tokens import TokenStore

    # Tokens depend only on where state/ is, which every shipped config leaves at its default:
    # a config is needed only by a deployment that moved it.
    home = resolve_home(args.home)
    given = args.config or os.environ.get("OMNIA_LLM_CONFIG")
    paths = _config(given, home).paths if given else PathsConfig.under(home)
    store = TokenStore(paths.tokens_file)
    if args.action == "list":
        rows = store.names()
        for row in rows:
            print(f"{row['name']:24} issued {row['created']}")
        if not rows:
            print("(no tokens)")
        return 0
    if not args.name:
        print(f"token {args.action}: a name is required", file=sys.stderr)
        return 2
    if args.action == "revoke":
        revoked = store.revoke(args.name)
        # The gateway adopts the old key file at every start: leave it and a restart un-revokes.
        retired = args.name == auth.LEGACY_TOKEN and auth.retire_legacy_key(
            paths.legacy_key_file)
        if revoked or retired:
            print(f"revoked {args.name!r} — effective on the next request")
            return 0
        print(f"no token called {args.name!r}", file=sys.stderr)
        return 1
    token = store.issue(args.name)
    print(token)
    print(f"\nIssued for {args.name!r}. Shown this once only — paste it into Omnia as the "
          "endpoint's API key.", file=sys.stderr)
    return 0


def _devices(args: argparse.Namespace) -> int:
    from omnia_llm.devices import detect

    probe = detect(args.probe)
    print(f"probe: {type(probe).registry_name}")
    for device in probe.list_devices():
        state = "free" if device.is_free else "busy"
        print(f"  {device.id:10} {device.name:28} {device.memory_used_mib:>6}/"
              f"{device.memory_total_mib} MiB  {device.utilization_pct:>3}%  {state}")
    return 0


def _models(args: argparse.Namespace) -> int:
    import omnia_llm.platforms  # noqa: F401 - registration
    from omnia_llm.devices import detect
    from omnia_llm.engines import ENGINES

    config = _config(args.config, resolve_home(args.home))
    backend = type(detect(config.devices.probe)).registry_name
    width = max(len(spec.id) for spec in config.models)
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
    for mistake in mistakes:
        print(f"omnia-llm: {mistake}", file=sys.stderr)
    return 1 if mistakes else 0


def _capabilities(args: argparse.Namespace) -> int:
    from omnia_llm.managed import Capabilities, ManagedHome

    home = ManagedHome(resolve_home(args.home))
    report = Capabilities.here(home).report(current_mode=home.mode() if home.managed else "")
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"omnia-llm {report['version']} on {report['os']} {report['arch']}")
    for mode, state in report["modes"].items():
        if state["supported"]:
            engine = "fetched" if state["engine_ready"] else "not fetched"
            print(f"  {mode}  supported: {state['backend']} (llama.cpp build {engine})")
        else:
            print(f"  {mode}  not supported: {state['reason']} [{state['reason_code']}]")
        for model in report["recommended_models"][mode]:
            if model["recommended"]:
                print(f"       recommended model: {model['id']} ({model['size_mb']} MB)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="omnia-llm", description="Serve self-hosted models to Omnia.")
    sub = parser.add_subparsers(dest="command", required=True)
    homed = argparse.ArgumentParser(add_help=False)
    homed.add_argument("--home", help="the folder state, logs and downloads live under "
                                      "(default: $OMNIA_LLM_HOME, or this checkout)")

    serve = sub.add_parser("serve", parents=[homed], help="run the gateway")
    serve.add_argument("-c", "--config")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.set_defaults(func=_serve)

    token = sub.add_parser("token", parents=[homed], help="issue, list or revoke access tokens")
    token.add_argument("action", choices=("issue", "list", "revoke"))
    token.add_argument("name", nargs="?")
    token.add_argument("-c", "--config")
    token.set_defaults(func=_token)

    devices = sub.add_parser("devices", help="what this machine can run on")
    devices.add_argument("--probe", default="auto")
    devices.set_defaults(func=_devices)

    models = sub.add_parser("models", parents=[homed],
                            help="the configured models and whether they fit here")
    models.add_argument("-c", "--config")
    models.set_defaults(func=_models)

    capabilities = sub.add_parser("capabilities", parents=[homed],
                                  help="what this machine can run as a managed install")
    capabilities.add_argument("--json", action="store_true", help="the full report, as JSON")
    capabilities.set_defaults(func=_capabilities)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, KeyError, ValueError, RuntimeError) as exc:
        print(f"omnia-llm: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
