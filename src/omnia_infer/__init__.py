"""omnia-infer (0.3 and before: omnia-llm): self-hosted models behind one lazy, token-guarded,
OpenAI-compatible gateway, built for the Omnia Anki add-on and usable by any client.

The layers, each open for extension through a registry (``registry.py``):

* ``devices``    — where a model can run (``@register_device_probe``); each platform's probe
  lives in ``platforms``: NVIDIA, ROCm, Apple Silicon, Vulkan, CPU.
* ``engines``    — how a model is served: vLLM, diffusers, MLX, llama.cpp, faster-whisper
  (``@register_engine``).
* ``managed``    — what this machine can run as a managed install, and the pinned builds and
  models; above ``devices``, below ``server`` and the CLI.
* ``server``     — the OpenAI-compatible gateway: tokens, lockout, lazy start, idle stop, the
  setup API.
* ``cli``        — the ``omnia-infer`` command, one class per subcommand.
* ``config``, ``forms``, ``workers`` — the TOML config, request bodies, and the engines' own
  server processes.

See CONTRIBUTING.md ("Code layout") for the whole tree.
"""

__version__ = "0.5.0"
