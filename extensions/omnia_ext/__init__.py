"""Our code inside servers that others wrote: faster kernels for some models, and the few answers a
stock server lacks. Every engine runs without it.

    base.py      Optimisation: one change made inside an engine, switched on by a model's options
    registry.py  one engine's optimisations, each registered by itself; picks those a model names
    guard.py     VersionGuard: only on the versions an extension was tested with
    kernels/     the op library: one calculation each, for each kind of chip; it knows no engine
    mlx/         inside mlx-lm's own server

An engine's folder here holds an ``extension.toml`` (which engine, which machines, which versions),
a ``__main__.py`` the engine is started through, and its changes. It imports this frame and
``kernels/``, never another engine's folder; nothing here imports ``omnia_infer``, nor the reverse.
"""
