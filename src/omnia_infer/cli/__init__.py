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
given with ``--llamacpp-binary``), ``device``, ``token``, ``port_in_use``, ``failed``. Exit
codes: 0 done; 1 refused or failed; 2 a usage mistake; 3 ``serve`` found its port in use.

The package:

    command_line.py       CommandLine: the parser built from the commands, and main()
    commands/             one Command class per subcommand
    config_source.py      ConfigSource: the config from -c, the environment, or the home
    failure.py            Failure: an error said on stderr and as a JSON line, with its code
    json_error_parser.py  JsonErrorParser: argparse, whose usage mistakes are a JSON line too
"""

from omnia_infer.cli.command_line import CommandLine, main

__all__ = ["CommandLine", "main"]
