"""omnia-infer (0.3 and before: omnia-llm): self-hosted models behind one lazy, token-guarded,
OpenAI-compatible gateway, built for the Omnia Anki add-on and usable by any client.

The layers, each open for extension through a registry (``registry.py``):

* ``devices``  — where a model can run: NVIDIA, ROCm, Apple Silicon, Vulkan, CPU
  (``@register_device_probe``).
* ``engines``  — how a model is served: vLLM, diffusers, MLX, llama.cpp (``@register_engine``).
* ``managed``  — what this machine can run as a managed install, and the pinned builds and
  models; above ``devices``, below ``server`` and the CLI.
* ``server``   — the OpenAI-compatible gateway: tokens, lockout, lazy start, idle stop.
"""

__version__ = "0.4.0"
