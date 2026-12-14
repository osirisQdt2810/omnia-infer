"""The op library's core (§6.12, D41).

    registry.py   OpRegistry: every ops/<op>/op.toml, read strictly
    dispatch.py   Dispatcher: an implementation per device, dtype and shape, with reasons
    impl.py       KernelImpl: the base of every op's own implementation base
    metal.py      MetalSource: a Metal body and its headers, built per set of constants;
                  SplitkSizing: a split-k kernel's grid per shape
    extension.py  Extension, EngineContext, AdditionalConfig: an optimisation an engine's
                  extension applies, driven by the model's additional_config
    extension_registry.py  ExtensionRegistry: one engine's optimisations by id, each
                  registered by itself; resolve() picks a model's
"""
