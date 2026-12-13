# Installed from Omnia

Omnia can install omnia-infer on the computer that runs Anki, start it, and connect to it, so that
its AI features work without a cloud account. It does this from **AI settings → Native runtimes**
in Omnia; Omnia's own guide shows the buttons. This page says what omnia-infer does in such an
install.

## What is installed, and where

Everything goes into one folder that Omnia owns: omnia-infer itself with its speech engine, and
later the llama.cpp build, the models and the libraries they need, the access token's fingerprint
and the logs. Installing downloads no model: it takes a few hundred megabytes and a minute or two.
Uninstalling from Omnia removes the folder and everything in it. Nothing is installed elsewhere,
and nothing needs administrator rights.

## Installing models, and the processor or the GPU

Once it runs, its endpoint card in Omnia's **Keys** has a row for each kind of model (text, speech
recognition): **CPU** or **GPU**, and a list of the models this computer can run in that mode.
Each says **Installed** or **Download**, with its size. Choosing one that is not installed and
saving downloads it, with progress and a Cancel button; once installed, it can be picked
anywhere in Omnia. Every installed model stays usable: the text model can use the GPU while
speech recognition runs on the processor, and two features may use two different models. A
model installed for the processor is downloaded again for the GPU: the two modes are separate
downloads.
omnia-infer tells Omnia which models suit this computer in each mode and lists those first; the
others still run, but slowly or with little memory to spare. The 🗑 on an installed model's row
removes it (for both modes) and says how much disk it frees.

- **CPU** works on every computer it supports: Windows, macOS and Linux on 64-bit Intel or AMD
  processors, and Macs with Apple Silicon.
- **GPU** uses Metal on a Mac with Apple Silicon, CUDA with an NVIDIA GPU on Windows and Linux,
  and Vulkan for other GPUs. Speech recognition uses the GPU on a Mac with Apple Silicon and on an
  NVIDIA GPU; on an AMD or an Intel GPU it has no GPU mode and runs on the processor. On a Mac,
  `whisper-large-v3-turbo` in GPU mode answers about three times faster than on the processor
  ([which to pick](apple.md#which-speech-model)).
- The first speech model picked in GPU mode on an NVIDIA GPU also downloads NVIDIA's cuBLAS
  libraries (about 600 MB), once.
- A text model's first download in a mode also downloads llama.cpp for that mode. Installing it
  for the other mode later downloads the other one too; both are kept.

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

Each download is checked against its known size and fingerprint before it is used. A download
that is interrupted, cancelled or is not the expected file is thrown away. Before downloading,
omnia-infer checks there is room on the disk; when there is not, it says how much it needs and how
much is free, and downloads nothing.

## While it runs

- It listens on this computer only, at the address Omnia shows, and every request needs the key
  Omnia shows. Other programs on the same computer can use it with that address and key.
- A model starts with the first request that uses it and stops after a while without one, to
  free memory. The first answer after a start is slower while the model loads; omnia-infer
  itself keeps running, and answers quickly again once the model has loaded. When the GPU has no
  room for one more model, the one used least recently makes way once it is idle.
- Before any model is installed, a request for text or speech is answered with "no text model is
  installed on this server yet" (or speech).
- When Anki closes, omnia-infer and its models stop with it, even if Anki was forced to quit. When
  Anki starts again, Omnia starts it again, unless you stopped it yourself.

## If something goes wrong

- **It will not start, or the first answer fails.** Open the log from Omnia. On Windows, an
  antivirus may have blocked `llama-server.exe`: allow it and press Restart.
- **"Not enough disk space".** Free the space the message names, or pick a smaller model.
- **"Port in use".** Another program took omnia-infer's port. Omnia picks another one and updates
  its connection.
- **Another program stopped working after a new key.** A new key replaces the old one: give that
  program the new key.
