"""The op library (docs/architecture.md §6.12): one calculation each, written for each kind of chip.
It knows no engine, and imports numpy only (a Metal kernel imports MLX when it is built).

    base.py      Kernel: what every kernel of every op is
    registry.py  OpRegistry: every ops/<op>/op.toml, read strictly
    dispatch.py  Dispatcher: a kernel per device, dtype and shape, and why each other was refused
    metal/       how a Metal kernel is loaded and built, for every op
    blocks/      pieces of kernel code that several ops put together, each naming its users
    ops/         one folder per op: op.toml, base.py, spec.py, reference.py, one folder per chip
"""
