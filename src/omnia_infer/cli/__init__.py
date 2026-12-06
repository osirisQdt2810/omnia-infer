"""``omnia-infer`` — run the gateway, manage tokens, and inspect what this machine can run.

    omnia-infer serve   [--host H] [--port P] [--exit-with-stdin] [--no-docs]
    omnia-infer token   issue <name> [--admin] | list | revoke <name> | adopt <name> --stdin
    omnia-infer devices [--probe auto|nvidia|rocm|apple|cpu|vulkan]

``models``, ``engines``, ``selection``, ``init`` and ``openapi`` (thin CLI wrappers around the
admin API ``serve`` already exposes over HTTP) and ``init``/home migration are not part of this
PR; see ``cli/commands/__init__.py``.

Every command but ``devices`` takes ``--home H`` (or ``OMNIA_INFER_HOME``, 0.3's
``OMNIA_LLM_HOME``): the folder relative paths, tokens, logs and downloads live under. Without
one, a checkout is its own home, as it always was.

A failure says why twice: an English reason on stderr (``omnia-infer: ...``), and one JSON line
on stdout, ``{"event": "error", "code": "...", "message": "..."}``. The codes: ``usage``,
``config``, ``unknown_model``, ``device``, ``token``, ``failed``. Exit codes: 0 done; 1 refused
or failed; 2 a usage mistake.

The package:

    command_line.py       CommandLine: the parser built from the commands, and main()
    commands/             one Command class per subcommand
    config_source.py      ConfigSource: the config from -c, the environment, or the home
    failure.py            Failure: an error said on stderr and as a JSON line, with its code
    json_error_parser.py  JsonErrorParser: argparse, whose usage mistakes are a JSON line too
"""

from omnia_infer.cli.command_line import CommandLine, main

__all__ = ["CommandLine", "main"]
