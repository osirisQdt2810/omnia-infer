"""What runs in a vLLM process.

    registrar.py  OotRegistrar: applies each registered optimisation on a supported vLLM
    registry.py   REGISTRY: this extension's optimisations, each registered by itself
    custom_op.py  VllmCustomOp: the base of an optimisation registered as a custom op
"""
