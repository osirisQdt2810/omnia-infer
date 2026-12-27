"""Kernels ops bound to mlx, one subpackage each. ``qmv4`` registers itself into
``runtime.registry.REGISTRY`` under the op's name; the fused ops (``qkv4``, ``qkrope``,
``qmvadd4``, ``qmlp4``) are bindings a model family's wiring calls (``models/qwen3``)."""
