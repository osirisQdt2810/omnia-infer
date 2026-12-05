# Installed from Omnia

Omnia can install omnia-infer on the computer that runs Anki, start it, and connect to it, so that
its AI features work without a cloud account. It does this from **AI settings → Native runtimes**
in Omnia; Omnia's own guide shows the buttons. This page says what omnia-infer does in such an
install.

## What is installed, and where

Everything goes into one folder that Omnia owns: omnia-infer itself, a build of llama.cpp for this
computer, the model, the access token's fingerprint and the logs. Uninstalling from Omnia removes
the folder and everything in it. Nothing is installed elsewhere, and nothing needs administrator
rights.

Each download is checked against its known size and fingerprint before it is used. A download
that is interrupted, or is not the expected file, is thrown away and fetched again on the next
try.

## The processor or the GPU

omnia-infer runs the model either on the processor (CPU) or on the GPU. It tells Omnia which this
computer supports, and which model it recommends for each:

- **CPU** works on every computer it supports: Windows, macOS and Linux on 64-bit Intel or AMD
  processors, and Macs with Apple Silicon.
- **GPU** uses Metal on a Mac with Apple Silicon, CUDA on Windows with an NVIDIA GPU, and Vulkan
  for other GPUs on Windows (AMD, Intel) and for GPUs on Linux.

When the GPU cannot be used, Omnia shows the reason omnia-infer gave:

| Reason | What to do |
|---|---|
| No GPU was found | Use the CPU. |
| The GPU's driver is missing | Install the driver from the GPU's maker. |
| The driver is too old | Update the driver; the message names the version needed. |
| No Vulkan driver | On Linux, install the Vulkan loader and your GPU's Vulkan driver. |
| Not supported on this system | An AMD GPU on Windows needs AMD's driver, which brings Vulkan. |
| An Intel Mac | These Macs have no GPU build: use the CPU. |
| Nothing built for this computer | omnia-infer has no llama.cpp build for this system; Omnia's other AI providers still work. |

Switching between CPU and GPU restarts omnia-infer, and downloads the other build first if it is
not there yet.

## While it runs

- It listens on this computer only, at the address Omnia shows, and every request needs the key
  Omnia shows. Other programs on the same computer can use it with that address and key.
- The model starts with the first request and stops after a while without one, to free memory.
  omnia-infer itself keeps running, and answers quickly again once the model has loaded.
- When Anki closes, omnia-infer and its model stop with it, even if Anki was forced to quit. When
  Anki starts again, Omnia starts it again, unless you stopped it yourself.

## If something goes wrong

- **It will not start, or the first answer fails.** Open the log from Omnia. On Windows, an
  antivirus may have blocked `llama-server.exe`: allow it and press Restart.
- **"Port in use".** Another program took omnia-infer's port. Omnia picks another one and updates
  its connection.
- **Another program stopped working after a new key.** A new key replaces the old one: give that
  program the new key.
