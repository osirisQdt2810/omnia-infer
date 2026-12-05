# The setup API

How a program chooses what a managed omnia-infer serves: its mode (the processor or the GPU) and
its text and speech models, fetched on demand with progress, over the same address and token
scheme as everything else. Omnia uses it for an install on the learner's computer and for a
server it was given an admin token for; any client may.

Everything here needs a token (`Authorization: Bearer <token>`). Reading needs any token; a change
needs an **admin** token. A server listens on its own machine only unless its config says
otherwise; reach a remote one through an SSH tunnel or a private network such as Tailscale
rather than publishing an admin token's reach to the internet.

## Tokens and their scope

| Scope | May |
|---|---|
| (none) | Use the models, read `/status`, `/capabilities`, `/setup`; set the idle timeout; stop and warm the models |
| `admin` | All of that, and `PUT /setup`, `DELETE /setup/job` |

`omnia-infer token issue <name> --admin` makes an admin token. `omnia-infer token adopt <name>
--stdin --admin` records one a client generated; run against a token already adopted under the
same name, it adds the scope to it. Tokens written by 0.3 have no scope: they are use-only.

A token without the scope a route needs gets `403` (`"type": "forbidden"`). That is not a wrong
token, and does not count towards the lockout (ten wrong tokens in ten minutes lock an address out
for fifteen).

## `GET /capabilities`

What this machine can run, and what it serves. 0.3's keys are unchanged (`version`, `managed`,
`os`, `arch`, `current_mode`, `modes`, `detected`, `memory`, `recommended_models`,
`models_present`); `recommended_models` lists text models only, as before, without the ones not
worth running in a mode. 0.4 adds:

```json
{
  "kinds": ["text", "stt"],
  "models": {
    "text": {"cpu": ["<entry>", "..."], "gpu": ["<entry>", "..."]},
    "stt":  {"cpu": ["<entry>", "..."], "gpu": ["<entry>", "..."]}
  },
  "engines": {"llamacpp": {"installed": true, "source": "pinned", "backend": "cuda",
                           "tag": "b12977"},
              "faster_whisper": {"installed": true, "gpu": "cuda", "gpu_libs_ready": false}},
  "selection": {"mode": "gpu", "text": "qwen3-4b-instruct-2507-q4_k_m", "stt": ["whisper-small.en"]},
  "control": {"can_setup": true, "admin": true, "reason_code": "", "reason": ""},
  "mode_error": null,
  "disk": {"free_mib": 120000}
}
```

Each entry describes one pinned model in one mode:

```json
{"id": "whisper-large-v3", "kind": "stt", "engine": "faster_whisper", "size_mb": 3091,
 "needs_mib": 4700, "runs_on": "gpu", "fits": true, "viable": true, "recommended": true,
 "default": false, "present": false, "licence": "MIT", "language": "multilingual"}
```

- Every model of a kind is listed in both modes: each runs in either.
- `runs_on`: where it runs in that mode. A speech model runs on the GPU only through CUDA (an
  NVIDIA GPU); on a Mac, an AMD or an Intel GPU it runs on the processor in GPU mode too.
- `needs_mib`: the memory it needs where it runs. `fits`: whether that fits what the mode has to
  spare (half the RAM on the processor or Apple's unified memory, a discrete GPU's memory less
  1 GB), beside the selected text model when both run on the same device; `null` when the memory
  cannot be read. On a Mac the text model (GPU) and a speech model (processor) share the same
  memory, so the text model is counted there too.
- `viable`: whether it is fast enough to recommend there (a 26B model, or Whisper large, runs on a
  processor, too slowly to offer).
- `recommended`: viable, and not known not to fit. Several can be. `default`: exactly one per kind
  and mode, the one to start with.
- `present`: its files are downloaded.
- `control` is answered for the token asking. `can_setup` is true for an admin token on a managed
  home; otherwise `reason_code` is `not_admin` or `not_managed` (a server whose models are set in a
  hand-written config file).
- `modes.<mode>.reason_code` says why a mode is not supported. Beside the hardware's own codes
  (`no_gpu`, `driver_missing`, `driver_too_old`, `unsupported_os`, `unsupported_hardware`,
  `vulkan_missing`), 0.4.1 adds two about the llama.cpp server: `glibc_too_old` (this Linux's glibc
  or libstdc++ is older than the prebuilt build needs; the reason names both versions) and
  `engine_unusable` (the server's own llama-server is missing or not executable). `no_build`
  stays: nothing is pinned for this machine. A mode a machine lacks something for is reported
  as not supported; it is never run another way instead (an NVIDIA GPU whose driver is too old
  is not used through Vulkan). An NVIDIA GPU that is found decides GPU mode, even beside another
  GPU that could run: fix what it reports. Every one of these is decided before anything is
  downloaded.
- `engines.llamacpp` is the llama.cpp server of the selected mode (the processor's when none is
  selected). `source` is `pinned` (a prebuilt build: `backend`, `tag`; `installed` once
  downloaded) or `local` (one the operator built and set with `init --llamacpp-binary`: `path`,
  with the user's home shown as `~`, and `backend` as far as can be told from the file: `cuda`,
  `rocm`, `metal`, `vulkan` or `cpu`).
  When the mode cannot run, `reason_code` and `reason` say why, as in `modes`.
- `mode_error`: set when the configured mode could not be served (a GPU whose driver is gone); the
  server then serves on the processor, so it can be switched back.

## `GET /setup`

```json
{"selection": {"mode": "cpu", "text": "qwen3-1.7b-q4_k_m", "stt": ["whisper-small.en"]},
 "job": {"id": "e055cc57fdba", "state": "fetching", "request": {"mode": "cpu", "text": "...",
         "stt": ["..."], "load": true},
         "step": "model", "name": "model.bin", "done": 244318208, "total": 483545366,
         "percent": 50, "error": "", "error_code": ""}}
```

`job` is the last setup run, or the running one; before the first, its `state` is `idle`.

| `state` | Meaning |
|---|---|
| `fetching` | Downloading what is missing. `step` says what: `engine` (the llama.cpp build), `gpu_libs` (the CUDA libraries for speech on NVIDIA), `model`; `name` which file; `done`/`total` its bytes; `percent` the whole download's progress |
| `applying` | Writing the config and switching the server onto it. Requests in flight finish first (up to 5 minutes); new ones wait, then reach the new models |
| `loading` | Starting the chosen models; done when each answers |
| `done` | Serving the selection |
| `failed` | `error_code` and an English `error` say why; the config is unchanged unless the failure came while loading |
| `cancelled` | Stopped during the download (or the server stopped); the config is unchanged unless the server stopped while it was loading |

Poll it about once a second while a job runs. `percent` is `-1` while there is nothing to count.

## `PUT /setup` (admin)

```json
{"mode": "gpu", "text": "qwen3-4b-instruct-2507-q4_k_m", "stt": ["whisper-large-v3-turbo"],
 "load": true}
```

Every key is optional: one left out keeps the current choice, `""` or `[]` clears it. `load`
(default `true`) starts the models once applied. The answer is `202` with `GET /setup`'s body, or
an error, `{"error": {"message": "...", "type": "<code>"}}`:

| Status | `type` | When |
|---|---|---|
| 400 | `bad_request` | The body is not the shape above |
| 400 | `unsupported_mode` | The mode cannot run here; the message gives the reason and its code |
| 400 | `engine_unusable` | The mode's llama.cpp server cannot run here: a glibc too old for the prebuilt build (`glibc_too_old`), or the server's own llama-server missing (`engine_unusable`). Refused before anything is downloaded |
| 400 | `unknown_model` | No model is pinned under that id |
| 400 | `wrong_kind` | A speech model given as `text`, or a text model in `stt` |
| 400 | `engine_missing` | Speech asked for, and this install has no speech engine (the `stt` extra) |
| 400 | `unavailable` | Something the selection needs is not pinned for this machine (a llama.cpp build, say) |
| 403 | `forbidden` | The token is not an admin token |
| 409 | `not_managed` | The server runs a hand-written config |
| 409 | `busy` | A setup is already running: poll it |
| 507 | `disk_full` | Not enough free disk for what must be downloaded (with a margin); nothing was downloaded |

A job that fails later reports, in `job.error_code`: `fetch_failed` (a download failed or was not
the pinned file), `disk_full`, `apply_failed`, `drain_timeout` (requests were still running after
5 minutes; nothing changed), `load_failed` (a model did not start; the message names it and why,
ending with the last lines it printed, such as a library it could not load, with tokens and the
server's home folder masked), `engine_unusable` (the llama.cpp build cannot run here),
`cancelled` (by `DELETE /setup/job`, or the server stopping), and `failed` for anything else
(the message says what).

The selection is kept in the home's `config.toml`, so a restarted server serves the last one. A
home set up by omnia-llm 0.3's `init` counts as managed too: its mode and text model are its
selection until the first change writes the new form.

## `DELETE /setup/job` (admin)

Cancels the running job's download: the file being fetched is deleted and the config stays as it
was. `409` with `no_job` when nothing runs, and with `too_late` once the downloads are done and
the new setup is being applied or loaded (it can no longer be stopped half-way).

## Speech recognition: `POST /v1/audio/transcriptions`

OpenAI's multipart request: `file`, `model`, and optionally `language`, `prompt`, `temperature`,
`response_format` (`json`, `text`, `verbose_json`) and `timestamp_granularities[]` (`word`,
`segment`); `word_timestamps=true` asks for words too. `model` picks a speech model by id; any
other name (`whisper-1`) gets the first one. With none set up, the answer is `501`
(`not_configured`).

- `json`: `{"text", "language", "confidence", "model", "duration"}`
- `text`: the text alone
- `verbose_json`: `{"task", "language", "duration", "text", "segments": [{"id", "start", "end",
  "text", "avg_logprob", "no_speech_prob", "confidence"}], "model", "confidence"}`, and with words
  asked for, `"words": [{"word", "start", "end", "probability"}]`

Times are seconds, `probability` and `confidence` between 0 and 1. An English-only model (`.en`)
always transcribes English. Silence answers `text: ""`. A body over 120 MB is `413`; an empty
file, an unknown format or a file that is not audio is `400`.

## The command line

The same choices without a server: `omnia-infer init --home H [--mode cpu|gpu] [--text <id>]
[--stt <id>]... [--shared] [--llamacpp-binary PATH]` writes the config (what is left out is kept,
the llama-server set with `--llamacpp-binary` included; `""` goes back to the prebuilt build;
its JSON line has the chosen server as `llamacpp`), and `models fetch`,
`engines fetch llamacpp --backend <backend>` and `engines fetch cuda-libs` download what it needs.
Every command that fails prints one JSON line on stdout, `{"event": "error", "code": "...",
"message": "..."}`, beside its reason on stderr. The codes are `usage`, `config`, `unknown_model`,
`fetch_failed`, `disk_full`, `engine_unusable` (a glibc too old for the build `engines fetch`
was asked for, or a `--llamacpp-binary` that does not start, with the loader's words), `device`,
`token`, `port_in_use` and `failed`. A fetch reports its
progress as JSON lines too: `{"event": "download", "name", "done", "total"}`, then
`{"event": "ready", "path"}`. Exit codes: 0 done, 1 failed, 2 a usage mistake, 3 `serve` found
its port in use.
