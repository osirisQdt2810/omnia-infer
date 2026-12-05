"""Hardware platforms, one package each: how to find its devices, and any engine that runs
ONLY there.

    nvidia/  NVIDIA GPUs, found with nvidia-smi
    rocm/    AMD GPUs, found with rocm-smi
    apple/   Apple Silicon: unified memory, plus MLX, which runs nowhere else
    vulkan/  any GPU with a Vulkan driver: named by a config, never picked by ``auto``
    cpu/     any machine: the fallback when no accelerator is found

An engine that runs on several platforms (vLLM, diffusers, llama.cpp) lives in
``omnia_infer.engines`` instead. Importing this package registers every probe and every
platform-only engine.
"""

from omnia_infer.platforms import apple, cpu, nvidia, rocm, vulkan  # noqa: F401 - registration
