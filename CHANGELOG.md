# Changelog

## Unreleased

- **The code is laid out by responsibility.** No behaviour changes: the commands, their flags,
  JSON lines and exit codes, the HTTP API, config keys and environment variables are as in
  0.4.1. The command line is one class per subcommand, the gateway's routes one router per area,
  and the larger classes are split into collaborators. The layout and its rules are in
  [CONTRIBUTING.md](CONTRIBUTING.md#code-layout).

## 0.4.1

Found on a GPU server running Ubuntu 22.04: GPU mode downloaded llama.cpp's prebuilt CUDA build
and a 17 GB model, then the model would not start, and the setup said only "exited with code 1".
The prebuilt Linux CUDA build needs glibc 2.38 and GLIBCXX_3.4.32 (Ubuntu 24.04); 22.04 has
glibc 2.35.

- **A mode the machine cannot run is reported, before anything is downloaded.** Each pinned
  Linux build records the glibc and libstdc++ it needs, and they are compared with this
  machine's. When they are too old, the mode is not supported, with the new reason code
  `glibc_too_old` and both versions in its reason (`/capabilities`: `modes`, `engines.llamacpp`).
  `PUT /setup` refuses it with `400 engine_unusable`, and `engines fetch llamacpp` with the
  `engine_unusable` error code, without downloading anything.
- **A mode is never run another way instead.** An NVIDIA GPU whose driver is too old (or that has
  no driver, or a glibc too old for the CUDA build) makes GPU mode unsupported, with the reason;
  it is no longer used through the Vulkan build in its place.
- **Your own llama-server.** `omnia-infer init --llamacpp-binary PATH` runs every llama.cpp model
  on a llama-server you built, instead of a prebuilt build. `init` runs its `--version` once and
  refuses it, with the loader's words, when it does not start. It is kept in `[managed]
  llamacpp_binary`, so later `init` runs and `PUT /setup` changes keep it; `""` goes back to the
  prebuilt build. `/capabilities` reports it as `engines.llamacpp = {"source": "local", "path",
  "backend"}`; a configured server that is missing or not executable is `engine_unusable`.
- **A model that fails to start says why.** The failure (the setup job's `error`, a `502`) now ends
  with the last lines the engine printed, such as `version 'GLIBC_2.38' not found`, with tokens and
  the server user's home folder masked.
- The prebuilt Linux CPU and Vulkan builds run on Ubuntu 22.04 (glibc 2.34 and GLIBCXX_3.4.30 are
  enough); only the CUDA build needs 24.04.

## 0.4.0 and earlier

See the release tags' notes on GitHub.
