"""What runs in the engine process.

    serve.py         ExtServer: the launcher
    loader.py        LoadPatch: the version-guarded wrap of mlx-lm's loader
    registry.py      REGISTRY: this extension's optimisations, each registered by itself
    optimisation.py  MlxOptimisation: the base of an optimisation that swaps a loaded model's
                     layers
    quantised.py     QuantisedLinear: a 4-bit quantised linear as the fused ops read it
"""
