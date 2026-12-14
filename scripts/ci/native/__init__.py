"""The native modules' CI and release driver (docs/architecture.md D39, CONTRIBUTING "Native
modules in CI"): every native module (a Rust crate, a Go program, an extension such as
``extensions/kernels/``) declares itself in a ``ci.toml`` beside its sources; one
``Native (<os>)`` job per OS runs the affected ones, and ``release.yml`` builds what their
``[release]`` tables name.

    descriptor  Descriptor, Command: one module's ``ci.toml``, read strictly
    catalog     ModuleCatalog: the descriptors found in a checkout, filtered by OS and by change
    outputs     GithubOutput: a step's outputs
    check/      the PR job: GitChanges, ModuleRunner (one module in a log group), RunSummary
    release/    the release: ReleaseSpec (``[release]``), ReleasePlan (what a tag releases),
                ReleaseCommands (the kits themselves: ``scripts/build/bundle.py``)
    __main__    NativeCli: ``affected``, ``toolchains``, ``run`` and the release's commands

Stdlib only up to the kits (Python 3.11+, or ``tomli``): the job runs it before installing
anything.
"""
