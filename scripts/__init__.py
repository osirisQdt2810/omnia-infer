"""omnia-infer's repository tools, grouped by job, one tool a module, each run from the checkout
as ``python -m scripts.<group>.<tool>`` (the shell scripts as ``scripts/server/<name>.sh``).

    build/      gateway_worker (the native worker's binaries), wheels (our wheels), bundle
                (the per-platform release kits)
    deps/       lock_engines: the engine locks compiled from the manifest
    bench/      mac_engines (the Mac's text engines measured against each other, D42),
                stt_models (the speech models' bench), memory (their peak memory)
    contracts/  record_gateway_http, record_templates: the conformance vectors recorded
    ci/         native (the native modules' CI and release driver), private_denylist
    server/     install.sh, run.sh, smoke_test.sh: running a server

None of it ships in the omnia-infer package.
"""
