# Changelog

## Unreleased

### Added

- **TinyASR, an extra speech model for a processor** (`tinyasr-en-es-it-pt`: English, Spanish, Italian,
  Portuguese): 34 MB to fetch, about 150 MB of memory while it runs. Meant for whole sentences, where its
  accuracy is not measured here: on a single word it often hears nothing, and Whisper is the better choice. No default changes. A request names its language
  (without one: English); `prompt` is text whose words it listens for. It cannot be prepared yet: its engine
  gets its builds (macOS arm64, Linux and Windows x86_64) once the `omnia-infer-tinyasr` wheels are published
  (architecture D55).

### Fixed

- **A sound format that cannot be made is answered 400, not 500.** `POST /v1/audio/speech` says which format it
  refused before it speaks anything; an engine without PyAV says to ask for `wav`.

## 1.8.0 (2026-12-28)

The code has the shape of the way a request takes: one folder for each station, one folder for each
engine (architecture D54). What a client, an operator or Omnia uses is as it was, but for what stands
here. And Vietnamese speech that can be installed again, in 25 voices.

### Added

- **`guidance`, an option of an image model**: how closely a picture follows its prompt. Unset, it is what
  it was: 0 for a model of at most 4 `steps`, 5 for one of more.
- **VieNeu-TTS v3 Turbo** (`vieneu-tts-v3-turbo`): Vietnamese speech in 25 voices, 15 from the North, 2
  from the Centre and 8 from the South, at 48 kHz, on the processor of a Mac, a Linux or a Windows
  computer. About 100 MB to prepare and 520 MB to fetch; 1.5 GB of memory while it runs. A request names
  a voice as it is written (`Phạm Tuyên`) or without its marks (`pham-tuyen`). Code, weights and voices
  are under Apache-2.0. Only the preset voices are offered: none is taken from a recording.
- **A model of your own may be of any kind.** A `[[models]]` block took `text`, `image` and `stt`; it takes
  `embeddings`, `tts`, `vad` and `ocr` too.

### Fixed

- **NeMo transcribes a recording** (Nemotron Speech Streaming on a CUDA card), and a live stream at any
  rate. Its pinned package list lacked PyAV, which both need, so every recording was answered `500` and
  only a live stream at 16 kHz worked. A server that has prepared it is offered the update.
- **No question to a llama.cpp model is lost any more on a connection that `llama-server` ends.** It
  promises to keep a connection, and ends it right after a streamed reply; a question sent on it in that
  moment was answered `500`, about one in a hundred with 32 at once. Each has a connection of its own
  now. As before, a question that an engine has read is never sent to it a second time.
- **Piper's Vietnamese voice can be fetched again** (`piper-vi_VN-vais1000-medium`). Its address meant the
  newest state of the voices' repository, where the file was replaced in December: from then on every
  release refused it for its checksum. It names a version now, with the bytes it always had.
- **What the server says of an error names a file without its folders.** A request that could not be read
  (no JSON, a field missing) was answered with the path of a source file; it says now what is wrong and
  where: `the request cannot be read: body.model: Field required`. An engine of ours that failed, a model
  that ran out of memory while it started and a preparation that `pip` gave up passed on words with paths
  in them. The log has the whole: the model's, with the trace, or the server's, where a failed preparation
  left no word before.
- **An engine starts without waiting for the DNS.** Each of ours asked for this machine's name when it
  opened its port, which nothing used; on a network with a slow DNS a model took seconds longer to load.
- **A second machine's engines run this version's code after an upgrade**, as the server's own do: its
  agent points them at it when it starts. They kept the worker code of the version that had prepared
  them.
- **A node agent that is told to stop ends, with Python 3.10 and 3.11 too.** Told in the moment it
  registered with its coordinator, it went on for ever: a rolling upgrade or a service manager's stop
  waited for it in vain.
- **With several gateway workers, a node is no longer taken for lost because of another.** Connections to a
  dead node that failed late counted against the node its model had moved to, and three of them made
  that one lost, too. And a request whose model is unloaded while it waits is refused, never sent to the
  port the model had.
- **A request whose turn comes while its model is still loading waits for it.** A model that lost its
  node, or whose engine crashed, may be started again before a request that waited has its turn; that one
  went to the new engine at once, and was answered `503`.
- **A silent minute no longer ends a voice-activity stream.** One that sent nothing for that long (a muted
  microphone) was closed as soon as another recording called; it is kept for ten minutes, as long as a
  recording may last.
- **Your own `llama-server` serves a model you wrote by hand, too** (`init --llamacpp-binary`, a
  `[[models]]` block with `engine = "llamacpp"`). Such a model was told no build was installed. Its own
  `binary` option, where it has one, comes first.

### Changed

- **A Kokoro request that names no voice is spoken** with the model's own (its `voice` option,
  `af_heart`); it was refused. A voice Kokoro does not have is the request's fault: `400`, where it was
  `500`.
- **A Piper voice's WAV carries that voice's own rate.** It said 22,050 Hz whatever the voice, so one of
  16,000 Hz sounded too fast. The catalog's voice has 22,050 Hz and sounds as before.
- **An option nobody knows is an error for every engine** when the model starts (`unknown option(s) ...;
  known: ...`). Kokoro and Silero ignored one written under `[engines.<name>]`.
- **On a Mac, Apple's Vision is an engine of its own** (`apple_vision`; it was a second reader inside
  `rapidocr`): 10 MB to prepare instead of 110, and PP-OCRv6's 31 MB are fetched only where PP-OCRv6
  reads. The request, the reply and the model's id are the same. A Mac that has prepared page reading
  goes on without preparing anything. To read with PP-OCRv6 there (`OMNIA_INFER_OCR_READER=model`),
  prepare and fetch the model with that set; back on 1.7.2, prepare it again.
- **Voice activity offers an update once.** Its pinned package list is its own now, with the versions it
  had; until you take the update it goes on as it is. MLX offers one for its new extension.
- **Names in the logs are new**: a line's `logger` is the module it comes from, and modules have moved; a
  model's log says `loaded (cpu, int8)` or `loaded (kokoro)`, and a voice's process is titled `omnia-infer:
  speech synthesis`. An engine of ours is started by one command, `python -m omnia_infer.engines.worker`.
- **A model takes a free port each time it loads**, and another one if somebody was faster; a server of one
  process kept the first it had chosen, and a start failed while another program held it. `GET
  /admin/status` says port 0 for a model that has not been loaded yet. Warming a model up (`POST
  /admin/warm`) loads it and asks its engine nothing.
- **The release kits are 1.8.0's**, with the Go gateway worker rebuilt. They hold that and omnia-infer's own
  wheel: `omnia-kernels`, `omnia-ext-mlx` and `omnia-ext-vllm` are no packages of their own any more; what
  they held comes with omnia-infer.

### Removed

- **VietTTS** (`viet-tts`, the engine `viet_tts`). Its package can no longer be installed, so no server
  could prepare it. A request that names it is told to use `vieneu-tts-v3-turbo`, and a server whose
  `config.toml` still names it says so when it starts.

### Measured

- **1.7.2 and 1.8.0 side by side**, each question to one and then to the other; the median. On a Mac (M4):
  first word of a chat with Qwen3 4B 1,111 and 1,109 ms; a recording of 1 to 7 s with Whisper turbo 1,484
  and 1,480 ms; a sentence with Kokoro 924 and 921 ms, with Piper 166 and 169 ms. On Linux with an NVIDIA
  card: a recording 257 and 250 ms. The answers are the same.
- **What the gateway adds to a first word**, on the Mac: 3.62 and 3.63 ms with one process and 8 chats at
  once; 1.59 and 1.56 ms with four Go workers and 32 at once, at 3,564 and 3,630 requests a second. A
  server of one process uses 0.7 MB more memory (1 %), one with four Python workers 17 MB less.
- **VieNeu-TTS** on the Mac: loaded in 1.2 s; "cảm ơn" spoken in 0.2 s, a sentence of 4 s of sound in
  0.8 s.
- **Questions lost on a connection that `llama-server` ends**, of 1,500 streamed: with 32 at once through
  four Python workers 23 before and none now, with 4 at once through four Go workers 8 and none.

### Compatibility

- Nothing to do for a client: the routes, bodies, error codes, scopes, metrics, commands, config keys,
  environment variables and the five contracts are the same, but for the additions above;
  `docs/openapi.json` differs from 1.7.2's in its version only. Of the files Omnia copies, only a class's
  name in a comment has changed.
- **Upgrading.** The first start points every prepared engine at the new code by itself; no engine is
  prepared again and no weights are fetched. As for each minor version, a coordinator and its nodes are
  upgraded together.
- **Going back to 1.7.2** works: install it again, and its first start points the engines back. MLX as 1.8.0
  has prepared it then runs without our kernels until it is prepared again, and so must page reading be on
  a Mac.
- **Python imports** from inside the package (`omnia_infer.inference`, `.server`, `.workers`) are gone: they
  were never promised (D38). `omnia_infer.client` is where it was.

### For contributors

- The tree is the flow: `client`, `gateway`, `router`, `coordinator`, `agent`, `engines`, `library`, `core`,
  `bootstrap`. An engine is `engines/<kind>/backends/<engine>/`, both of its halves in it, and found by its
  place. CONTRIBUTING ("Code layout") has the tree, the rules and how to add a model, an engine, a kind, a
  step of the request, a scorer.
- A request takes the steps of the gateway's `Pipeline` (`gateway/pipeline/stages/`). A place for it is asked
  for through `Admission` and held as a `Grant`, in one process and in a gateway worker alike.
- A replica is what the coordinator holds of a running model; the process is the agent's (`EngineProcess`),
  wherever it runs. "Worker" is our code inside an engine's environment, and a gateway worker.
- `extensions/omnia_ext/` is the kernels and the MLX extension in one package, `extension.toml` its tested
  versions; `scripts/build/wheels.py` is gone.

## 1.7.2 (2026-12-27)

A call the engine refuses is refused, for vectors and pictures too; and a server's own pause loses
no node.

### Fixed

- **`POST /v1/embeddings` and `POST /v1/images/generations` pass on an engine's refusal**: its
  status and its error, as every other route does. They answered `200` with an empty `data`, so an
  input too long, or an engine out of memory, looked like a result with nothing in it.
- **A server that stood still for a moment no longer loses its healthy agents** (nodes, `--agents
  per-gpu`). Starved or paused for longer than a lease (5 s by default), it declared every agent
  lost before it read the reports they had sent: their models were unloaded, and requests were
  refused with `engine_busy` until one had registered again. The time it stood still now counts
  against no lease; an agent that is really gone is lost that much later.

### Changed

- **The release kits are 1.7.2's**, with the Go gateway worker rebuilt at 1.7.2.

### Compatibility

- Nothing changes for a call that succeeds; `docs/openapi.json` differs from 1.7.1's in its version
  only. A client that took an empty `data` for a refusal now gets the 4xx or 5xx.

## 1.7.1 (2026-12-27)

Soft words are kept, and a server recognises and ends its own models.

### Fixed

- **Words said softly no longer come back empty** from Whisper on faster-whisper (every CPU build
  and CUDA): its speech detector kept only what it was sure of (0.5) and dropped whole short clips.
  It keeps likely speech now (0.15).
- **A model no longer outlives a server that was killed outright** (macOS, Linux). Each of our
  workers ends by itself within seconds once the process that launched it is gone; it used to stay,
  its model loaded, until the next reboot. The worker's `--exit-with-parent` flag, which nothing
  passed, is gone.
- **A server knows its own model where the driver names it by an id this machine does not have**
  (a container's PID namespace): its card counted as another user's, and the next model was refused
  there. Such a process is ours only when it came with our model and nothing else can explain it; in
  any doubt it stays another's.
- **`he'll`, `we'll`, `she'd`** are scored by the sounds of `he`, `we` and `she`, not of `hell`,
  `well` and `shed`.
- **Piper speaks again.** The worker's front passed it a voice and a speed it did not take, so every
  request failed.

### Changed

- **The release kits are 1.7.1's**, with the Go gateway worker rebuilt at 1.7.1.

### Added

- **CI's `Voice-activity worker` legs** (Linux, macOS, Windows): the engine's own lock, the
  model's pinned file, and the worker's tests on the real detector.

### Compatibility

- Nothing on the wire changes; `docs/openapi.json` differs from 1.7.0's in its version only.

## 1.7.0 (2026-12-25)

Where a live recording is speech: a small model that tells a voice from a breath, a chair or
chewing while the microphone is open.

### Added

- **`WebSocket /v1/audio/activity`** (architecture D52), served by a new model kind, `vad`. The
  first text frame is `{"type": "start", "model": "silero-vad", "sample_rate": 48000}`, then
  16-bit mono PCM in binary frames (8 to 96 kHz). The server answers `ready` (`window_ms`), then
  `activity` events: `first`, the number of the first window they cover, counted from the first
  sample sent, and `probabilities`, how likely each window is speech (0 to 1). `cancel`, or closing
  the socket, ends it; a refusal is one `error` event. Scope `infer.audio`, checked on the
  handshake.
- **`silero-vad`**: Silero VAD v6.3 (MIT, 2.2 MB) on the new **`silero`** engine: ONNX Runtime on a
  CPU, macOS, Linux and Windows, from the locks `sentence_onnx` already has.
  `OMNIA_INFER_VAD_DETECTOR` = `auto` | `silero` picks the worker's detector.
- **The client**: `InferClient.stream_activity(ActivityStart(...))` returns an `ActivityStream` of
  `ActivityEvent`s; `ApiPaths.AUDIO_ACTIVITY`; `AudioStream`, the base it shares with
  `TranscriptStream`.

### Changed

- **The release kits are 1.7.0's**, with the Go gateway worker rebuilt at 1.7.0.

### Fixed

- **`events()` of a live stream ends quietly when its own side closes it** while a read waits; it
  raised `OSError` ("Bad file descriptor").
- **A client that leaves a live socket without a word** no longer logs an exception on the server.

### Measured

- **Mac (M4)**, a 48 kHz stream sent as it would be recorded: an answer follows the sound it judges
  by 11 ms (median; p95 16, worst 20); a stream opens in 20 to 28 ms, or 2.0 s when the model has to
  start. The worker holds 81 MB.

### Compatibility

- Additive only (D38): a route, a model kind, an environment variable and client classes;
  `docs/openapi.json` is a superset of 1.0's. An error frame of `/v1/audio/stream` no longer spells
  out the fields it leaves at their defaults.

## 1.6.0 (2026-12-23)

Text read off a page: a scanned book page, a photo of one or a PDF's page comes back as its text
in reading order, with every block, line and word where it stands on the page.

### Added

- **`POST /v1/ocr`** (architecture D51), a new model kind, `ocr`. A multipart form: `file` (a PNG
  or JPEG image, or a PDF), `model`, `language` (`en` by default) and, for a PDF, `page` (from 0)
  and `dpi` (72 to 600, 200 by default). The reply: `text` (a line per line, a blank line between
  paragraphs and between columns), `blocks` (paragraphs in reading order) of `lines` of `words`,
  each with its `bbox` (pixels of the page image, origin top left) and `confidence` (0 to 1), and
  `page`, `pages`, `dpi`, `width`, `height`, `reader`. A language the model does not read here
  is refused (400). Scope `infer.ocr`, granted by `use`.
- **`pp-ocrv6-small`**: PP-OCRv6's small detector and recogniser (Apache-2.0, 31 MB), on the new
  **`rapidocr`** engine: RapidOCR on ONNX Runtime, a CPU on macOS, Linux and Windows, with
  pypdfium2 for a PDF's page. On macOS the worker reads with **Apple's Vision** instead, the
  native reader, and Vietnamese there too; `OMNIA_INFER_OCR_READER` = `auto` | `native` | `model`
  picks it (auto: native where it loads).
- **The worker's reading order**: the page straightened by its lines' median slope, then cut
  recursively (a column gutter first, then a heading, a section or a page number), rows joined,
  paragraphs split at a wider gap or an indented first line.
- **The client**: `InferClient.ocr(model, file, filename, language=, page=, dpi=)` returns an
  `OcrPage` (`OcrBlock`, `OcrLine`, `OcrWord`); `ApiPaths.OCR`.
- **`python -m scripts.bench.ocr_engines`**: makes book pages from public-domain text (one and
  two columns, clean, scanned and badly scanned) and measures each engine's character and word
  error rates, the paragraphs it found and its seconds per page.
- **CI's `OCR worker` legs** (Linux, macOS, Windows): the engine's own lock, the model's pinned
  files, and the worker's tests on the real readers.

### Changed

- **The release kits are 1.6.0's**, with the Go gateway worker rebuilt at 1.6.0 (it knows the
  `infer.ocr` scope).

### Measured

- **Mac (M4)**, 6 made pages (`scripts/bench/ocr_engines.py`), the mean of each: Apple's Vision
  0.35 % CER, 1.31 % WER, 0.31 s a page; PP-OCRv6 small on ONNX Runtime's CPU 0.11 % and 0.81 %,
  1.18 s, every paragraph found; Tesseract 5.5 (CLI) 0.2 % on clean and scanned pages but 53 to
  93 % on the badly scanned ones, 0.41 s; docTR (FAST and CRNN on OnnxTR's CPU) 0.95 % and 5.1 %,
  4.2 s. So a Mac reads with Vision (four times faster, as accurate as needed) and every other
  machine with PP-OCRv6. Vietnamese (a made page): Vision 1.6 % CER scanned, PP-OCRv6 16 % (it
  loses the diacritics), so only Vision reads it. Peak memory while reading: PP-OCRv6 873 MiB
  resident, Vision 255.

### Compatibility

- Additive only (D38): a route, a model kind, a scope (`use` grants it, as it grants every model
  kind), an environment variable and client classes; `docs/openapi.json` is a superset of 1.0's.

## 1.5.1 (2026-12-21)

### Fixed

- **A word written with an apostrophe the CMU dictionary lists without one** ("D'oh" is listed
  as "doh") had no phonemes, so `/v1/audio/score` gave that candidate the floor score
  (`log 1e-10`), and every other candidate looked about 10^8 times likelier. The dictionary
  phonemizer now tries the word joined ("doh"), then without a clitic ending ("what's" → "what").
  A listed form ("mcdonald's") still wins.

## 1.5.0 (2026-12-20)

Live transcription: words come back while the speaker is still talking, and a final pass over
the whole utterance corrects them once they stop (two passes, as in Google's two-pass and
NVIDIA's cache-aware streaming).

### Added

- **`WebSocket /v1/audio/stream`** (architecture D50). The client sends a `start` frame (model,
  language, sample rate, an optional `final_model` and `endpoint_ms`), then 16-bit
  little-endian mono PCM in binary frames, then `finish` (or `cancel`). The server answers
  `ready` once the model listens, `partial` events (everything heard so far) as the audio
  arrives, one `endpoint` after the speaker stops (a pause of `endpoint_ms` after the voice,
  1200 ms by default), and after `finish` one `final`: the whole utterance decoded again with
  the model's full context, or by `final_model`. A refusal is one `error` event with the error
  body every route answers with. The token rides on the handshake (`Authorization`) with the
  mode header, checked like any request (scope `infer.audio`).
- **The `stream` capability**, and `stream_languages` on `/v1/models` rows: the languages a model
  transcribes live. A language it cannot stream is refused with the new error code
  `language_unsupported` (400), whose `languages` names those it can.
- **Live models.** Parakeet TDT 0.6B v2 (English) and v3 (25 European languages) stream on a Mac;
  **Nemotron Speech Streaming 0.6B** (`nemotron-speech-streaming-en-0.6b`, English, NVIDIA Open
  Model License) is new, on the new **`nemo`** engine: NeMo 3.1 and torch 2.9.1 for CUDA 12.6 on
  Linux with an NVIDIA GPU, a cache-aware FastConformer transducer that also transcribes whole
  files.
- **The speech worker's `POST /v1/audio/stream`**: the gateway's calls for an open stream
  (`open`, `feed`, `finish`, `cancel`), each naming its session; the worker resamples, follows
  where the voice was last heard, and decodes with the model's streamer: `RedecodeStreamer` (the
  model's own pass over the audio so far, any engine) or a native one (`NemoCacheAwareStreamer`;
  `ParakeetMlxStreamer`, parakeet-mlx's cache-aware decoding). `OMNIA_INFER_STT_STREAMING` =
  `auto` | `native` | `redecode` picks it (auto: the one each engine's bench measured faster at
  the same quality).
- **The client**: `InferClient.stream_transcription(StreamStart)` returns a `TranscriptStream`
  (`send_audio`, `finish`, `cancel`, `events()`), over a stdlib WebSocket client
  (`omnia_infer.client.streaming`); `StreamStart`, `StreamEvent`, `StreamEventType`,
  `ModelObject.stream_languages`, `ErrorCode.LANGUAGE_UNSUPPORTED`.
- **`python -m scripts.bench.stt_streaming`**: streams spoken sentences through a gateway in real
  time and reports when `ready`, the first partial, each partial's lag, the endpoint and the
  final came, and the final's word error rate.

### Changed

- **The gateway depends on `wsproto`** (pure Python, on the `h11` uvicorn already uses): uvicorn's
  WebSocket protocol.
- **The Go gateway worker tunnels a WebSocket handshake** to its supervisor (and the bytes both
  ways after its 101), as the Python workers serve it themselves.
- **The sound-alike table moved** with its service into `server/services/speech/` (internal).
- **The release kits are 1.5.0's**, with the Go gateway worker rebuilt at 1.5.0.

### Measured

- **Mac (M4, Parakeet TDT 0.6B v2 on MLX)**, 30 spoken questions in three voices: decoding the
  whole utterance again every 320 ms costs 134 ms a feed (p95 237 ms) at 2.7 % WER, the first
  partial after 0.41 s; parakeet-mlx's cache-aware decoder costs 322 ms a 480 ms feed at 4.2 %
  (a narrower window: 131 ms at 83 %; full attention: 110 ms at 11.9 %), so `auto` redecodes on
  MLX. The final pass: the model's full context, 157 ms at 2.7 %, against whisper-large-v3 (MLX,
  8-bit) at 2125 ms and 3.3 %. Through the gateway (12 sentences, 20 ms chunks in real time):
  the first partial 0.40 s after the first audio, partials 95 ms behind the audio, the final
  146 ms after `finish`, 1.9 % WER.
- **CUDA (RTX A5000, NeMo)**: Nemotron Speech Streaming at 160 ms chunks, 35 ms a chunk at 0.9 %
  WER (80 ms chunks: 1.8 %; 560 ms: 1.2 %; 1120 ms: 1.5 %); the FastConformer hybrid large
  streaming model 26 ms at 4.8 %; Parakeet TDT v2 whole 77 ms at 3.0 %. The final pass: the
  model's full context, 52 ms at 0.9 %, against whisper-large-v3 (faster-whisper fp16) at 292
  ms and 3.3 %. Its worker, live: a 320 ms feed in 81 ms, the final in 77 ms, 0.9 % WER.
- **Vietnamese** (6 questions, macOS's Linh voice): no live model hears it: Parakeet v2 101 %
  WER, v3 99 %; whisper-large-v3 1.2 %. A client transcribes Vietnamese from a whole recording.

### Compatibility

- Additive only (D38): a new WebSocket route, a capability, a listing field, an error code and
  client classes; `docs/openapi.json` is a superset of 1.0's (a WebSocket has no OpenAPI entry).
  An engine env prepared by 1.4 is re-pointed at 1.5's worker package when `serve` starts.

## 1.4.0 (2026-12-19)

The sounds recogniser scores candidates too: a word Whisper's language prior keeps mishearing
("pounce" heard as "Pounds" by every Whisper model, with or without a prompt, and scored 15 %
by Whisper's own teacher-forced score) is weighed by its sounds alone.

### Added

- **`POST /v1/audio/score` on a phoneme model** (architecture D49): `wav2vec2-phonemes-large`
  now has the `score` capability. Each candidate is turned into phonemes by the same G2P that
  answers `reference_text` (espeak-ng, else the CMU dictionary), mapped to the recogniser's
  vocabulary (stress marks dropped), and force-aligned to the clip with the CTC forward
  algorithm under the model's own distribution, no language model; `logprob` is the
  log-likelihood divided by the phoneme count, `tokens` that count, and each row's new
  `phonemes` the symbols scored. A candidate holding a word the G2P does not know is answered
  `tokens` 0, no phonemes, at the floor. The reply adds `heard` (what the recogniser heard, its
  phonemes with a space between them, as a transcription hears them) and `phoneme_inventory`.
- **The client**: `TranscriptScore.phonemes`, `TranscriptScores.heard` and
  `TranscriptScores.phoneme_inventory` (empty from a Whisper model).

### Changed

- **The release kits are 1.4.0's** (`omnia-infer-1.4.0-<os>-<arch>.zip`), with the Go gateway
  worker rebuilt at 1.4.0.

### Unchanged

- A Whisper model's score and its reply, byte for byte (no `phonemes` key on its rows).

### Measured

- A learner's take of "pounce" (every Whisper model wrote "Pounds"): heard `p aʊ n s`;
  "pounce" -0.81 and "pounds" -2.02 per phoneme, so "pounce" is 3.4 times as likely.

### Compatibility

- Additive only (D38): new reply fields and a new capability on one listing row;
  `docs/openapi.json` is a superset of the 1.0 contract. An engine env prepared by 1.2 or 1.3
  scores as it is (numpy and onnxruntime were already there).

## 1.3.0 (2026-12-18)

Two hearing hints for a client that knows what a clip should say: a Whisper model scores
candidate transcripts against the clip, and the gateway names the words that sound like a word.

### Added

- **`POST /v1/audio/score`** (architecture D48): a transcription's multipart form (`file`,
  `model`, `language`) with one `candidates` field per candidate transcript (at most 16, each at
  most 1000 characters; the clip at most 30 s) answers each candidate's mean natural-log
  probability per token, teacher-forced through the Whisper decoder on the clip encoded once
  (`scores[]`: `text`, `logprob`, `tokens`; plus `model`, `language`, `duration`). Without a
  `language`, a multilingual model detects it and the reply says which. faster-whisper scores
  through CTranslate2's alignment, mlx-whisper through the decoder's logits, both over the text
  tokens alone, so the two engines agree. A model that cannot score answers 400.
- **The `score` capability** on every Whisper and Distil-Whisper model's `GET /v1/models` and
  `GET /admin/models` row.
- **`GET /v1/audio/neighbours?word=&limit=&language=`** (architecture D48): up to 8 English
  words that sound like a word ("pounce": "pounds", "bounce", "pounced"), for a transcription's
  `prompt`; none for a word the table does not hold, or another language. The gateway answers
  from a table shipped in the package (58,000 words, 0.8 MB, read on first use), built by
  `scripts/build/sound_alikes.py` from CMUdict with a feature-weighted phoneme edit distance and
  ranked by wordfreq's frequencies. The table is under CC BY-SA 4.0
  (`server/services/data/NOTICE.md`).
- **The client** gains `InferClient.score()` and `InferClient.neighbours()`, the
  `TranscriptScore`, `TranscriptScores` and `SoundAlikes` shapes and their two paths.

### Changed

- **The release kits are 1.3.0's** (`omnia-infer-1.3.0-<os>-<arch>.zip`), with the Go gateway
  worker rebuilt at 1.3.0 (it relays both new routes to the supervisor).

### Compatibility

- Additive only (D38): two new paths, a new listing capability and new client methods;
  `docs/openapi.json` is a superset of the 1.0 contract. An engine env prepared by 1.2 scores
  as it is: nothing new is installed.

## 1.2.0 (2026-12-15)

Five speech-recognition model families on a Mac (its CPU and its GPU), a sounds recogniser for
pronunciation, and a Mac's GPU placement that sees the machine's real memory use.

### Added

- **New speech models** (architecture D45), each with a measured memory need: **Parakeet TDT
  0.6B v2** (English) and **v3** (25 European languages), on the Mac's GPU (`parakeet_mlx`) and
  as an int8 export on its CPU (`sherpa_onnx`); **Distil-Whisper large-v3, medium.en and
  small.en** on the existing Whisper engines (English only; large-v3 on a processor is marked
  too slow); **Moonshine tiny and base** on a Mac's CPU (`sherpa_onnx`). The new engines have
  builds for macOS on Apple silicon only in 1.2; Distil-Whisper runs wherever faster-whisper
  does. Canary-1B-flash is not offered: no public int8 export runs on sherpa-onnx.
- **A sounds recogniser** (architecture D46): `wav2vec2-phonemes-large` (wav2vec2 lv-60, its
  uint8 ONNX export) on a Mac's CPU (`wav2vec2_onnx`) hears IPA phonemes, not words. A
  transcription may send `reference_text` (at most 1000 characters): the reply then carries
  `reference_phonemes` (the text's phonemes, word by word, from espeak-ng, or the CMU dictionary
  when espeak-ng will not load) beside `phoneme_inventory` and, for `verbose_json`, each heard
  phoneme with its time (`phonemes`). The reference never reaches decoding, and this model never
  takes a `prompt`.
- **`capabilities`** on every `GET /v1/models` and `GET /admin/models` row: `prompt` (a
  transcription's `prompt` biases what the model hears: every Whisper model and Distil-Whisper
  small.en; the bench measured a prompt hurting Distil medium.en and large-v3),
  `word_timestamps`, `phonemes`. Empty for a hand-configured model.
- **`OMNIA_INFER_G2P`** = `auto` (default) | `espeak` | `cmudict`: where a sounds model's
  reference phonemes come from; on the worker's command line as `--g2p`.
- **`scripts/bench/stt_models.py`**: the speech models' accuracy, latency and peak memory on a
  Mac, and `--check-fit`, which fails a declared need below the measured peak.

### Changed

- **A Mac's GPU placement sees the machine's real memory use** (architecture D47): the Apple
  device reports the memory the kernel does not count as available as used, so the OS, Anki and
  every CPU-mode model are counted. A GPU load that does not fit unloads an idle model first,
  waits for a busy one, or is refused when the machine cannot free enough; before, all of the
  Mac's memory counted as room for the GPU.
- **The speech worker's backends sit behind one `Recogniser` ABC** (architecture D45), one
  command-line template for every speech engine (`--engine <name>` always; the variant's
  `additional_config` as `--additional-config`). A segment from a backend that reports no
  probability carries `avg_logprob: null` and no confidence.
- **Measured needs folded into the catalog:** `whisper-small` and `whisper-small.en` on the
  Mac's GPU need 1900 MiB (was 1800).
- **The generated weights module writes one line per file** (`path size sha256`), so it stays
  short as the catalog grows.
- **The release kits are 1.2.0's** (`omnia-infer-1.2.0-<os>-<arch>.zip`), with the Go gateway
  worker rebuilt at 1.2.0.

### Fixed

- **A `[context]` warning names every engine it applies to**, names both the table and
  `OMNIA_INFER_CTX_SIZE` when the window came from the environment, and a `config.toml` that
  does not parse no longer escapes from `context_warnings()`.

### Measured

- **Speech models on an M4 16 GB Mac** (architecture section 6.5, "Speech models on a Mac,
  measured"): accuracy on TTS-spoken words and sentences, latency, and the worker's peak memory
  per variant and mode, from `scripts/bench/stt_models.py`.

### Compatibility

- Additive only (D38): new optional form field, reply fields, listing field and environment
  variable; `docs/openapi.json` is a superset of the 1.0 contract. Older clients ignore the new
  fields. An engine env prepared by 1.1 keeps working; the new engines prepare on first use.

## 1.1.3 (2026-12-15)

A stale or another engine's `[context]` setting no longer stops the gateway.

### Fixed

- **A `[context."<id>"]` key the selected engine does not use is ignored with a warning**,
  instead of refusing to start. A Mac whose GPU text moved to MLX (`[backends] "text.gpu" =
  ["mlx"]`) kept a table written for llama.cpp (`ctx_size`, `parallel`, `kv_cache_type`), and
  `serve` stopped with "MLX takes no context settings". Now MLX ignores all three, vllm-metal
  ignores a quantised `kv_cache_type` (its cache is always f16) and still runs `ctx_size` and
  `parallel`, and `serve` logs one warning per model and engine at start naming the model, the
  engine and the ignored keys. `OMNIA_INFER_CTX_SIZE` is treated the same way. A value invalid
  in itself, or one an engine uses but cannot run (a window beyond training, a cache type vLLM
  has no equivalent for), is still a `config` error at start.

### Added

- **`GET /admin/status` has `warnings`**: one line per setting the server ignored (above), read
  afresh on each call, so Omnia can show it. Empty from an older server.

### Changed

- **The release kits are 1.1.3's** (`omnia-infer-1.1.3-<os>-<arch>.zip`), with the Go gateway
  worker rebuilt at 1.1.3.

## 1.1.2 (2026-12-14)

Faster MLX decode on a Mac: Qwen3 4B's MLX variant runs fused decode kernels.

### Added

- **Fused decode ops** (architecture section 6.12, "Fused decode"): `qkv4` (the input norm and
  q, k, v), `qkrope` (the q and k head norms and RoPE), `qmvadd4` (a projection and its
  residual) and `qmlp4` (the norm, gate/up/SiLU x mul, down and the residual), each with a
  numpy reference, a CPU implementation and two Metal ones: `metal_v1` (split-k, the default)
  and `metal_exact` (MLX's own summation order, bit-identical to the stock ops).
  `qwen3.fused_decode` runs them on every decoder layer of a Qwen3 model's single-row decode
  step (prompts and batches stay stock); `{"exact": true}` picks the bit-identical kernels.
  `extensions/kernels/bench/ops/bench_fused.py` and
  `extensions/mlx/bench/models/qwen3/bench_qwen3_decode.py` measure them.

### Changed

- **Catalog:** Qwen3 4B's MLX variant runs `qwen3.fused_decode` (its `extensions` list the four
  fused ops); it is still the last of that model's engines on a Mac.
- **Our wheels are 1.2.0**: `omnia-kernels` and `omnia-ext-mlx` carry the fused ops, and
  `omnia-ext-vllm` (a skeleton, never installed) pins that `omnia-kernels`.
- **The release kits are 1.1.2's** (`omnia-infer-1.1.2-<os>-<arch>.zip`): they ship the 1.2.0
  wheels above and the Go gateway worker rebuilt at 1.1.2 (a worker reports its supervisor's
  exact version).

### Measured

- **Fused decode on an M4 16 GB Mac** (architecture section 6.12, "Fused decode"; clean rounds
  only): Qwen3 4B's MLX decode at 1.063x the stock rate in one process (40.4 against 43.0
  tok/s, 5 rounds x 4 prompts) and 1.049-1.055x through `mlx_lm.server` (TPOT 24.8 against
  23.7 ms, 5 rounds), TTFT unchanged or lower; 4 streams (batched, stock on both sides)
  1.00-1.01x. The default kernels agree with stock on 99.9% of next tokens; the exact ones are
  bit-identical. On for the catalog's MLX variant of Qwen3 4B.

### Compatibility

- No surface changes: HTTP `/v1`, the client, the CLI and config keys are 1.1.1's. Only a
  prepare of Qwen3 4B's MLX engine installs the new wheels.

## 1.1.1 (2026-12-14)

A patch for vllm-metal on the Mac: a 32768-token window failed to start.

### Fixed

- **vllm-metal's KV cache has headroom** (architecture D42): `--kv-cache-memory-bytes` counted
  one window as exactly `kv_bytes_per_token x --max-model-len`, and vLLM, which counts whole
  16-token blocks and holds one back, refused a 32768-token window on Qwen3 4B ("4.5 GiB KV
  cache is needed, which is larger than the available KV cache memory (4.5 GiB)"); the first
  GPU chat then failed with `internal_error`. A window is now its whole blocks, the null block
  and 2% more (4703 MiB at 32768 tokens, against 4608), and the memory placement asks for
  follows the same figure.
- **A window beyond the machine's budget is served shorter** rather than refused at start:
  where the weights and one window's cache are more than half of a Mac's memory, vllm-metal
  gets the longest `--max-model-len` that fits, and the model's reported context says so.

### Compatibility

- No surface changes: HTTP `/v1`, the client, the CLI and config keys are 1.1.0's. A new
  `Engine.fitted` hook returns the model unchanged for every engine but vllm-metal.
- The release kits are 1.1.1's (`omnia-infer-1.1.1-<os>-<arch>.zip`): the Go gateway worker
  rebuilt at 1.1.1 (a worker reports its supervisor's exact version), our wheels unchanged.

## 1.1.0 (2026-12-14)

omnia-infer 1.1: pins, speed and native pieces. Every file taken from outside is pinned in one
manifest, and a pin change runs only the tests it reaches. Each text model says how fast it will
run on this machine before anything is downloaded, and measures it after a prepare. A Mac's GPU
gains vllm-metal; a server gains a Go gateway worker (`[gateway] worker = "go"`) and, with the
`[kv]` extra, the KV keys and index in Rust. Each release ships one kit per platform. Every 1.0
surface is unchanged; what 1.1 adds is listed under Compatibility.

### Added

- **`deploy/deps/manifest.toml`**: the one place every pin lives (architecture D39), each with
  what uses it: the engine locks' pip roots per engine and platform, llama.cpp's archives, the
  shared cuBLAS wheels, the python-build-standalone builds and every catalog model's weights.
- **`omnia-infer deps check|impact|show|generate`**, a tool run from a checkout (the installed
  gateway never reads the manifest): `check` keeps the generated modules, the locks and their
  roots in step with the manifest (one JSON line per finding, exit 1 on any; exit 2 with no
  manifest); `impact <name>` and `impact --changed-from <ref>` say which engines, models,
  modules and tests a pin change reaches; `show` prints one entry or one field;
  `generate` refreshes each lock's sha256 and the generated modules.
- **CI:** a `deps` job (`deps check`, offline); a test plan, so a PR that changes only the
  manifest and its generated files runs the tests it reaches plus `tests/architecture` and
  `tests/contracts`; `deps-locks.yml` regenerates the touched locks with network and compares
  them byte for byte.
- **Per-machine speed** (architecture D40): each text mode of `GET /admin/models` carries
  `speed` (`tokens_per_second`, `prompt_tokens_per_second`, `source`: `estimated` or
  `measured`; additive), a roofline estimate from the device's vendor figures (a new hardware
  table) before any download, and `models list` prints it.
- **Calibration:** a prepare ends by measuring this machine's decode speed on each mode's
  engine (the smallest downloaded text model, one fixed prompt, at most 30 s, never while the
  device computes for anyone, never failing the prepare), and a fetch does too while that
  engine, mode and device was never measured; the result, in `state/calibration.json`, corrects
  every later estimate. **`omnia-infer models calibrate <model> --mode cpu|gpu`** measures again.
- **Metrics:** `omnia_infer_calibrations_total{engine,mode,outcome}` (`measured`, `skipped`,
  `failed`, `timeout`).
- **`native/rust/kv-keys`, the `omnia-infer-kv` wheel** (architecture D43): the KV block keys,
  each pool's prefix index and the agent's engine-hash map in Rust (PyO3, abi3 wheels for macOS
  arm64, Linux x86_64 and Windows x86_64), behind one ABC (`core/kv_keys`: `KvKeys`, with
  `PythonKvKeys`, the original code and the oracle, and `RustKvKeys`). It comes with the `[kv]`
  extra (`omnia-infer-kv==0.1.*`, published to PyPI by `kv-keys-v0.1.0`); the manifest pins each
  platform's file (`[[wheel]]` rows of ours with `install_into = ["extra:kv"]`, held to the
  extra's spec by `deps check`).
- **`src/omnia_infer/envs.py`**: environment knobs read lazily (`envs.NAME`), a malformed value
  falling back to its default. First knob: **`OMNIA_INFER_KV_KEYS=auto|python|rust`** (`auto`:
  Rust when the wheel imports, else Python; `rust` without it warns and runs Python).
- **`omnia_infer_kv_implementation_info{implementation}`**: `rust` or `python`, the KV keys and
  index the process runs.
- **CI:** a `native/rust/kv-keys` module of the `Native` job (the crate's fmt, clippy and
  tests; the KV tests on the native wheel and on the fallback, on Linux, macOS and Windows);
  `kv-wheels.yml` publishes the wheels on a `kv-keys-v*` tag.
- **A native gateway worker** (architecture D44): `[gateway] worker = "go"` (default `"python"`)
  runs `native/go/gateway-worker`, a gateway worker written from `omnia.gateway.v1` and its
  `PROCESS.md` in Go's standard library, in place of the Python workers, with no change on the
  wire or for clients. Its binaries are pinned per platform and release (macOS arm64, Linux and
  Windows x86-64: `[[artifact]]` rows, built reproducibly with the manifest's new `[[tool]] go`),
  fetched once into `<home>/bin/gateway-worker/<version>/` and verified, read first from
  `OMNIA_INFER_ARTIFACTS_DIR` on a host with no network; a native worker that cannot be had
  falls back to the Python workers with one warning. On Windows every native worker accepts on
  the shared socket (the Python workers' one-acceptor limit, Q17, does not apply).
- **HTTP transcript vectors** (`contracts/conformance/gateway/v1/http/`, recorded through the
  Python worker by `scripts/contracts/record_gateway_http.py`) and **metrics parity**: what a client sees,
  and the families and labels a worker reports, the same from any worker
  (`tests/contracts/test_gateway_http_swap.py`, `test_gateway_metrics_parity.py`).
- **`OMNIA_INFER_GATEWAY_WORKER=python|go`**, which wins over `[gateway] worker` for one run
  (an unset or malformed value leaves it to the config), a knob of `omnia_infer/envs.py`.
- **Metrics:** `omnia_infer_gateway_worker_info{implementation,version}` (the workers of each
  kind) and `omnia_infer_gateway_unread_prompts_total` (requests a native worker sent with no
  routing digest; always 0 for the Python workers), with gateway workers only.
- **CI:** a `native/go/gateway-worker` module of the `Native` job on Linux, macOS and Windows
  (gofmt, go vet, the Go tests, the gateway suites against the binary, and on Linux every
  pinned binary rebuilt and checked), in the merge gate; `release.yml` rebuilds the binaries at
  a tag and publishes them only when each matches its row (`scripts/build/gateway_worker.py`).
- **`kernels/` and `extensions/<engine>/`** (architecture D41): the op library, built as the
  pure-Python wheel `omnia-kernels` (a strict registry of `ops/<op>/op.toml`, a dispatcher that
  picks an implementation per device, dtype and shape and logs why each other one was rejected,
  and per op a spec, a numpy reference, implementations, tests and a microbenchmark); its first
  op, `qmv4`, the 4-bit decode GEMV of Qwen3 4B, on Metal through MLX's `mx.fast.metal_kernel`.
  `omnia-ext-mlx` installs into the mlx engine's venv and launches `mlx_lm.server` with
  version-guarded layer swaps; `omnia-ext-vllm` is a skeleton (Linux CUDA, not installed).
- **Catalog:** `qwen3-4b-instruct-2507-q4_k_m` gains an MLX variant (MLX's 4-bit export) after
  llama.cpp, preferred with `[backends] "text.gpu" = ["mlx", "llamacpp"]`; a variant's
  `extensions` lists the ops it may run, and its `additional_config` names the optimisations
  it uses with their options, per model (`{"qwen3.qmv4_mlp": {"impl": "metal_v1"}}`): each is
  an `Extension` (an op's binding, or a model family's wiring) that registers itself into its
  engine's registry and reads only its own table, and each op's implementations share an
  abstract base. The kernels and extensions keep sources (`src/`), tests and benchmarks apart,
  an extension laid out by role (`runtime/`, `system/`, `patch/`, `ops/<op>/`,
  `models/<family>/`).
- **The manifest** renders our wheels (`EXTENSIONS`, by engine), artifacts and source tarballs
  into `inference/engines/pins.py`, a wheel's `tested_with` into its package's `tested.py`
  (checked against the engine's locks), and MiniLM's pins into `workers/embeddings/pins.py`.
- **`scripts/build/wheels.py`** builds our wheels reproducibly and compares them with their rows;
  CI's `Native` job runs the op and extension tests and that comparison, and `release.yml`
  attaches the wheels to a tag's release. `OMNIA_INFER_ARTIFACTS_DIR` (development only) makes
  `prepare` take unreleased wheels from a folder, by name and pinned sha256.
- **vllm-metal, a Mac engine** (architecture D42): `vllm_metal`, vLLM through the vLLM
  project's Metal plugin (v0.35.0), on Apple silicon's GPU only (macOS 15), installed from its
  pinned lock into a Python 3.12 env. It runs MLX's own 4-bit files, shared with the MLX
  variant, batches continuously up to 16 requests unless `parallel` says otherwise, and sizes
  its KV cache (`kv_cache_gib`, or one whole window when larger) instead of taking a share of
  the Mac's memory. `qwen3-4b-instruct-2507-q4_k_m` gains a `vllm_metal` variant; an operator
  picks it with `[backends] "text.gpu" = ["vllm_metal", ...]`.
- **Manifest:** a `[[lock]]` root may be a wheel's URL (`name @ https://...`), pinned in the
  lock by that URL and its hash and checked by `deps check`; a row's `overrides` replace what
  the roots' metadata asks for (`uv pip compile --override`), and its `macos_target` sets the
  oldest macOS its wheels may need.
- **`scripts/bench/mac_engines.py`** measures the Mac's text engines on one model through the
  gateway, in interleaved runs at 1, 4, 8 and 16 streams: decode and total tokens a second,
  TTFT p50 and p99, peak memory, the roofline efficiency, the start to the first answer, and
  D42's decision rules.

### Changed

- **Releases are one kit per platform** (architecture D39): a `v<version>` tag attaches
  `omnia-infer-<version>-<os>-<arch>.zip` for macOS arm64, Linux x86-64 and Windows x86-64
  (omnia-infer's own wheel, that platform's gateway worker and our wheels, a `bundle.json` of
  their sha256s) and `SHA256SUMS`, and nothing else. The manifest pins each kit (`[[bundle]]`)
  and each member by its path and sha256; the gateway worker and the extension wheels are taken
  from the kit, fetched once per version into `<home>/bin/native/<version>/`, each member
  verified (`BundleFetcher`); `OMNIA_INFER_ARTIFACTS_DIR` may hold the kit itself, a complete
  offline install of omnia-infer (`pip install` of its inner wheel). One `release.yml` builds
  everything from the modules' `ci.toml` `[release]` tables; `kv-wheels.yml` is gone (the
  omnia-infer-kv wheels release on `kv-keys-v*` from `release.yml`, to PyPI).
- **`kernels/` is `extensions/kernels/`**, beside the engines' extensions; the wheels' bytes are
  unchanged.
- **`scripts/` is a package grouped by job**, each tool run as `python -m scripts.<group>.<tool>`:
  `build/` (`gateway_worker`, `wheels`, `bundle`), `deps/` (`lock_engines`), `contracts/`,
  `ci/` (`native`, `private_denylist`) and `server/` (`install.sh`, `run.sh`, `smoke_test.sh`,
  `generate_auth_token`); the guides name the new paths, and each lock's header its new command.
- **CI:** one `Native (<os>)` job per OS (ubuntu, macos, windows) runs every native module,
  replacing the per-module jobs (KV keys ×3, Go gateway worker ×3, kernels and extensions ×2):
  each module declares its toolchain, OSes, commands and paths in a `ci.toml` beside its
  sources, `python -m scripts.ci.native` discovers them and runs those the Test plan marks as
  affected, one log group and summary row each, and Rust or Go is set up only when needed. A new
  native module is a descriptor, with no workflow edit. The Go reference agent's checks run in
  the `Contracts` job.
- **On a Mac's GPU, `qwen3-4b-instruct-2507-q4_k_m` runs on vllm-metal** (macOS 15 or later;
  llama.cpp before it, MLX last), by measurement (architecture D42, §6.5). A Mac that served it
  on llama.cpp must prepare and fetch it for the GPU again (about 520 MB of runtime and 2.3 GB
  of MLX files), or keep llama.cpp with `[backends] "text.gpu" = ["llamacpp"]`. The machine
  report carries macOS's version (not on the HTTP surface), for `MacOsAtLeast`.
- `serve` warns once when the gateway worker `"go"` meets one gateway process (there is no worker
  to replace). Internally the multi-process gateway depends only on a `GatewayWorker` ABC
  (`PythonGatewayWorker`, `GoGatewayWorker`), chosen once by `GatewayWorkerSelector`.
- The llama.cpp archives, cuBLAS wheels and python-build-standalone builds
  (`inference/engines/pins.py`), the catalog's weights (`inference/catalog/entries/weights.py`)
  and the Kokoro worker's tables (`workers/tts/pins.py`) are generated from the manifest;
  `scripts/deps/lock_engines.py` compiles each lock from its `[[lock]]` row, with the row's
  `--exclude-newer`, and gains `--check`. faster-whisper's copy of the cuBLAS pins is gone: it
  reads llama.cpp's.
- A text model's `viable` is computed: it fits and its estimated speed here is at least 5
  tokens a second (`not_viable`'s reason names the speed: "too slow here (about N tokens/s)").
  Gemma 4 26B-A4B's CPU mode is no longer marked not viable: it is offered where it fits and is
  fast enough. Other kinds keep their static flag.
- A tokenizer lane answers its block keys packed (8 bytes each) rather than as a tuple of ints;
  `KvFeed` parses a batch's keys in one pass. Lane traffic is internal; `kv.v1` is unchanged.
- The mlx engine's plan installs the extension's wheels after its lock ("runtime add-ons"), so a
  prepared Mac shows the MLX runtime as `update_available`. An env that holds the extension
  launches through `python -m omnia_ext_mlx --served-model-name <id>`: `mlx_lm.server` alone loaded
  whatever a request's `model` named, and the gateway names the catalog id, so an MLX text model
  answered through the gateway with a Hugging Face error.

### Compatibility

- Additive only, as 1.0 promised: the HTTP surface still contains `contracts/http/v1/` whole
  (the OpenAPI document changes only its version; `speed` in `GET /admin/models` is an optional
  field), and no `.proto` changed.
- Added to the frozen surfaces: the config key `[gateway] worker`; the environment variables
  `OMNIA_INFER_KV_KEYS`, `OMNIA_INFER_GATEWAY_WORKER` and `OMNIA_INFER_ARTIFACTS_DIR`; the
  commands `deps check|impact|show|generate` and `models calibrate`; the metrics
  `omnia_infer_calibrations_total`, `omnia_infer_kv_implementation_info`,
  `omnia_infer_gateway_worker_info` and `omnia_infer_gateway_unread_prompts_total`; the
  gateway worker's HTTP transcript vectors (`contracts/conformance/gateway/v1/http/`) and
  `PROCESS.md`'s paragraph on the two shipped workers; `omnia-infer-kv` in the `[kv]` extra.
- A node agent must still share the coordinator's `major.minor`: upgrade a cluster's gateway
  and its nodes from 1.0 to 1.1 together.

### Measured

- **The Mac's text engines** (architecture §6.5, "Mac engines measured"; Qwen3 4B on an M4 16 GB
  shared with other work, three rounds, same-round ratios): at one stream vllm-metal decodes
  1.11x MLX and 1.52x llama.cpp (34.7, 30.8 and 25.2 tokens a second, medians); at 8 streams it
  serves 2.88x llama.cpp's total (142.7 against 49.6) with a TTFT p99 of 1.2 s against 24 s,
  and 3.19x at 16 streams, at 4.1-4.7 GB of memory. MLX grew to 10-11 GB at 8-16 streams and
  failed half of 16. From start to first answer: llama.cpp 5.1 s, MLX 5.6 s, vllm-metal 25.0 s.

- **Speed, an M4 16 GB Mac** (qwen3-4b-instruct-2507 Q4_K_M on llama.cpp, decode tokens a second
  at one stream; `bench`: 256 tokens, `--ignore-eos`, 3 runs; the first run on a cool machine):

  | Mode | Estimated, before calibration | `bench` | Calibrated after prepare |
  |---|---|---|---|
  | GPU (Metal) | 31.7 (−2.5%) | 32.5 | 33.5 (+3.1%) |
  | CPU | 24.9 (−1.6%) | 25.3 | 22.4 (−11.5%) |

  The CPU's calibration matches `bench` given the calibration's own 512-token prompt (21.8): a
  longer context costs the processor more per token. Repeat runs on the same machine, warm and
  sharing its processor with other work, drifted 20-40% from these, in both columns. The RTX
  3060 and two-RTX-A5000 rows are not measured yet.
- Native KV (`tests/fakes/kv_bench.py`, same-round ratios on a shared laptop): a precise route's
  KV work over a 150-block prompt and two candidates at 0.15× Python's time; the agent's ingest
  at 4.1× 0.17's rig; the supervisor's CPU a request at N = 4 with every prompt keyed 16% lower.
  0.19's absolute supervisor bar (274 µs) is not shown met.
- **qmv4 on an M4 16 GB Mac** (architecture section 6.12, "As built in 1.1"): correct on every
  case; not slower than `mx.quantized_matmul` beyond the noise margin on any of Qwen3 4B's
  decode shapes (1.01-1.07x on the quietest run, 101-105 GB/s); 99.3% next-token agreement
  over 32 prompts. End to end it served 0.90-0.96x the stock tok/s (each custom-kernel call
  costs MLX about 2.7 µs of CPU, 252 calls a decode step; 108 for `qwen3.qmv4_mlp`), short of
  the 1.03x bar: the extension is installed, and off for every model.
- **The Go gateway worker** (architecture §6.13, the ceiling rig, the median of three
  interleaved rounds): on a shared Linux server, 2278 req/s at N = 2 against 273 for the Python
  workers (8.3×) and 2488 against 528 at N = 4 (4.7×), at about a tenth of the workers' CPU a
  request; there the supervisor (about 400 µs a request) bounds the whole. On a 20-core Windows
  PC, 4752 against 242 req/s at N = 2 (every Go worker accepts). TTFT added at N = 2: 1.46 ms
  p50 and 5.14 ms p99, against 5.96 and 32.98 ms through the Python workers.

### Unchanged

- Every engine lock, byte for byte (all 23 regenerate identically from the manifest with uv
  0.12.23), and the catalog and every install plan (equal to a snapshot taken before the move).

## 1.0.0 (2026-12-13)

omnia-infer 1.0: what a server, an operator and another implementation rely on is now a promise.
The HTTP routes and error codes, the metrics, the client, the command line, the config keys and
the five wire contracts change only additively until a 2.0 (CONTRIBUTING.md, "Compatibility
promise"). And the cluster can be kept running while it changes: gateway workers are replaced one
at a time, and a node's agent, stopped by its service, drains before it exits, so nodes are
upgraded one at a time with no failed request. A desktop is unchanged.

### Added

- **`POST /admin/gateway/recycle`** (admin token): replaces the gateway workers one at a time,
  each replacement ready before the worker it replaces stops taking connections (on Windows all
  at once on a newly opened port, below); `409 busy` while one runs, `501 not_configured` with
  one process.
- **Agent drain:** a node agent told to stop (`SIGTERM`; `CTRL_BREAK` on Windows) drains first:
  nothing new is placed on it, its models' requests go to copies elsewhere (one is started on a
  free GPU when there is one), each of its copies is unloaded once idle, and it exits once it
  runs nothing. **`agent --drain-seconds`** (120 unless set; 0 stops at once) bounds it; a second
  signal stops it at once. `/admin/nodes` shows `draining`.
- **Metrics:** `omnia_infer_node_draining{node}`; `omnia_infer_gateway_worker_restarts_total`
  gains the reasons `recycled` and `rebound`.
- **Contracts:** `agent.v1` `Snapshot.draining` (field 5); `routing.v1` `ROUTE_STATE_DRAINING`
  (3); vectors `messages/Snapshot.draining.json` and `decisions/draining_replica.jsonl`;
  `contracts/http/v1/` (the 1.0.0 OpenAPI document and error codes, which a later version may
  only extend); the gateway worker's exit code 4 (its listener lost).
- **A reference agent in Go** (`contracts/reference/go-agent/`, CI only, never shipped): written
  from the contract alone, it passes the whole agent swap suite on every PR.

### Changed

- **`serve` starts its own agents with `--drain-seconds 0`:** a server's shutdown is unchanged.
- **A gateway worker's drain** stops accepting at once, then lets the connections it already
  accepted send their requests (up to 5 s) before it shuts down.
- **Merged `/metrics` with workers:** a worker's counters outlive it (a draining worker sends its
  metrics one last time before `Bye`, an unasked `MetricsSnapshot` with call 0; what a gone worker
  last showed is kept in the sums), and a worker that misses a scrape shows its last answer, so
  no counter goes down when a worker is killed or recycled.

### Deprecated

- Nothing. No route, flag, key or field served before 1.0 was an alias or fallback left to drop.

### Fixed

- **Windows with gateway workers:** a worker that crashed could leave every other worker unable
  to accept until omnia-infer was restarted. Its cause: asyncio's Windows loop lets only the first
  worker that accepts hold the shared socket. Now any worker's exit makes the supervisor bind the
  socket again and start every worker on it; connections queued on the old socket are reset, and
  new ones wait about a second or two. A recycle on Windows is the same rebind. Still, only one
  worker takes connections there: more workers add no throughput on Windows. `serve` no longer
  warns about workers on Windows. A worker is fenced only once it is ready, after 5 s without an
  answer to the supervisor's pings (15 s on Windows), and never while the supervisor's own loop
  stalled.
- **The tokenizer lanes** (0.19's review): a `--chat-template-content-format` launch argument
  leaves tokenising to the engine; keys from a tokenizer turned off while a job waited are not
  used; lanes starting together share one listener; a warm-up obeys the lane depth and a failed
  one no longer stops a lane; a lane's start and its answer share one timeout; shutdown no longer
  waits on a connection that never said who it is.

### Compatibility

- Frozen from here, changed only additively until 2.0: the HTTP surface (checked against
  `contracts/http/v1/` in CI), metric names and labels, the client, the CLI (flags, exit codes,
  JSON lines), config keys, public environment variables, `agent.v1`, `routing.v1`, `kv.v1`,
  `quota.v1`, `gateway.v1`, both `PROCESS.md` files and the conformance vectors.
- A node agent must share the coordinator's `major.minor` (patches may differ either way): nodes
  upgrade one at a time within a minor; across a minor, upgrade the gateway and its nodes
  together.
- `buf breaking` now also runs against the newest `v1.*` release tag.

### Unchanged

- A desktop and one process: every answer and `/metrics` line, byte for byte (the recorded
  session); the OpenAPI document gains only the recycle route.
- The client Omnia vendors.

### Measured

- **A rolling upgrade, live** (two RTX A5000, Qwen2.5-14B-Instruct-AWQ, two node agents on one
  host, one GPU each, a copy on each; 16 clients for 6 minutes, each node stopped by `SIGTERM` and
  started again as soon as it exited, the first at 60 s, the second at 180 s): 4,124 requests,
  **0 failed**; each node drained in 3 s and 4 s. While the restarted node's copy started again
  (about 80 s and 70 s), the other copy served alone: throughput fell from about 15 to 8
  requests a second, and the slowest first token took 1.2 s (69 ms median over the run).
- **A gateway recycle, live** (the same model on one GPU, `[gateway] workers = 4`, 64 clients of
  32 tokens for 2 minutes, `POST /admin/gateway/recycle` at 40 s): 5,549 requests, **0 failed**;
  the four workers were replaced in 5.4 s and the old ones gone at 6.9 s, with no dip in
  throughput beyond the run's own spread (46 requests a second; the slowest first token 458 ms).
  `/metrics` kept the replaced workers' counts in its sums.
- **N = 1 against 0.19.0** (the overhead rig, the median of 3 interleaved runs each): on a quiet
  laptop, TTFT added p50 −0.06 ms and gateway CPU −0.9%; on a loaded server, −0.3 ms and −3.8%.
  A desktop's answers are unchanged, byte for byte (the recorded session).
- **CI and a Windows machine:** a recycle under 64 clients fails no request (POSIX), and a
  rolling upgrade of two node agents over fake engines none (where a stop can be sent); a killed
  worker is recovered on every OS (Windows: by the rebind). On 0.20.0 a Windows machine showed
  every worker but one failing its first accept (`WinError 87`).

### Not in this release

- Capacity planning from `bench`, blue/green profile changes and a Helm chart (1.x).
- Rolling upgrades across minor versions (Q16).

### For contributors

- CONTRIBUTING gains "Compatibility promise", "Conformance as the contract" (each suite and how
  to run it against another implementation) and "Releasing" (the checklist).
- CI's `go-agent` job (go vet, the Go agent built at this version, both agent swap suites) gates
  the merge; the stale-descriptor hint names every proto.
- `GatewayWorkers.recycle()`, `SharedListener.renew()`, `RetiredSums`, `WorkerPool.retire()`,
  `ModelManager.start_retiring()`, `NodeAgent.draining()`.

## 0.20.0 (2026-12-13)

Speech recognition on a Mac's GPU: every Whisper model now runs on Apple silicon's GPU in GPU
mode (through mlx-whisper, D35), where it ran on the processor before. On an M4, Whisper medium
answers a 3.4 s recording in 1.9 s instead of 7.3 s, and transcribes 28.6 s in 3.4 s instead of
18.8 s. The model ids, `/v1` and the client Omnia vendors do not change: Omnia asks for the same
model in GPU mode, and omnia-infer picks the engine.

### Added

- **The `mlx_whisper` engine** (GPU mode on macOS/arm64/metal only): its own env from a checked-in
  lock (mlx 0.29.3, mlx-whisper 0.4.3, PyAV, numba; Python 3.13; about 130 MB to download), and
  a second variant on every Whisper id, pinned by commit, size and sha256 to mlx-community's
  conversions: fp16, except `whisper-large-v3`, which runs 8-bit. Its files go to `mlx/` in the
  model's folder, so GPU and CPU are separate downloads.
- **`[engines.mlx_whisper] cache_limit_mib`** (256 unless set): how much MLX keeps cached beyond
  what it uses.
- **Measured needs on an M4** (the worker's peak footprint × 1.15): tiny 800, base 1000, small
  1800, medium 3100, large-v3-turbo 2900, large-v3 3300 MiB.

| On an M4 (16 GB), median of 5 | processor | Mac GPU |
|---|---|---|
| medium, 3.4 s answer | 7.25 s | 1.93 s |
| medium, 28.6 s clip | 18.79 s | 3.43 s |
| large-v3-turbo, 3.4 s answer | 10.78 s | 3.01 s |
| large-v3-turbo, 28.6 s clip | 12.91 s | 3.58 s |

Language detected and word timestamps on, beside Qwen3-4B loaded on the GPU; with `language=en`
the medium answer takes 1.67 s on the GPU (4.46 s on the processor).

### Changed

- **The speech worker takes `--engine`** (`faster_whisper` unless given, or `mlx_whisper`) and
  `--cache-limit-mib`; faster-whisper's command line is unchanged.
- **Metal running out of memory** (`kIOGPUCommandBufferCallbackErrorOutOfMemory`, "Insufficient
  Memory", `[metal::malloc]`) reads as `insufficient_memory`, as CUDA's does.

### Fixed

- **A model's listed size is its largest variant's**, not the sum of every variant's (Whisper
  would have read as twice its size once it had two).

### Unchanged

- CUDA and every processor keep faster-whisper, its weights and its replies, byte for byte.
- The client Omnia vendors, and the OpenAPI document (its version aside).

## 0.19.0 (2026-12-12)

Cache-aware routing without the engine round trip: for a vLLM model served on more than one copy
with KV events, the process that routes (the gateway, or the supervisor with workers) now reads
a prompt's tokens itself, with the model's own tokenizer and chat template, in a few processes of
its own, as llm-d does, instead of asking a copy's `/tokenize` before every request (about 20 ms
each). It needs the new `[kv]` extra on the server; without it, or for a desktop, nothing
changes.

### Added

- **The `[kv]` extra** (`pip install "omnia-infer[kv]"`: `tokenizers` 0.22, the vLLM lock's own,
  and `jinja2`), for servers only; `scripts/install.sh` installs it. Omnia's desktop install
  never takes it, and nothing of it is imported unless a pool keys prompts.
- **Local tokenising** (D31, D32): the model's tokenizer files are found next to its weights (or
  in the Hugging Face cache for a hand config's repo id), its chat template rendered as vLLM
  0.16 renders a `/tokenize` body, in tokenizer lanes (`spawn` processes, at most 4, started at
  the first pool that needs them). A request the lanes cannot render exactly (its own
  `chat_template`, content parts, …) is measured by a copy as before; a lane too busy or too
  slow (100 ms) leaves the route approximate. A shadow check compares the first 32 local
  results per model, then one in 1024, with the copy's own `/tokenize`; one difference turns
  local tokenising off for that model and says so once.
- **The PrefixStore** (D33): each lane remembers the tokens of the prompt segments it has seen
  (a segment ends after a special token, so the tokens join exactly), so a repeated system
  prompt or history is tokenised once; a long new rest is keyed by its known start at once and
  tokenised in the background for the requests that follow.
- **`kv_overlap`** (D34), a scorer for precise routes: Dynamo's cost, a copy's requests under
  way plus the share of the prompt it would prefill, weighed by **`[routing] overlap_credit`**
  (more than 0 up to 1, 1 unless set). It weighs nothing unless a profile names it.
- **`[engines.vllm] local_tokenizer`** (true unless set): false leaves tokenising to the copies.
- **Metrics:** `omnia_infer_router_tokenize_total{outcome}` gains `local_ok`, `local_partial`,
  `local_unsupported`, `local_busy`, `local_timeout`, `local_error` and `local_mismatch`; a new
  family `omnia_infer_tokenizer_tokens_total{model,source}` (`cached`, `encoded`).
- **Contracts:** `routing.v1` `RouteProfile.overlap_credit` (field 6); `gateway.v1` `PromptInput`
  and `Admit.prompt` (field 8); `kv.v1` vectors gain `templates/` (recorded with vLLM's own code)
  and live tokenizer vectors for three model families; routing decision vectors
  `kv_overlap.jsonl` and `kv_partial.jsonl`.

### Changed

- **Gateway workers no longer tokenise.** Where a model's copies stream KV events, a worker sends
  the request with its `Admit`, and the supervisor keys it exactly as one process does.
- **`[engines.vllm] kv_events` stays opt-in**, and `kv_overlap` weighs 0 unless named: the live
  check below did not meet their bars.

### Fixed

- **A node-proxied copy routes precisely** with gateway workers (0.18 left it approximate), as
  the supervisor, not the worker, reads the prompt.
- **The supervisor's CPU per request:** the per-request frames are written and read by hand,
  byte for byte the same JSON (Q14).

### Unchanged

- A desktop, a llama.cpp pool, a pool of one copy and a pool without KV events: every answer,
  decision and `/metrics` line, byte for byte (the oracle and the recorded session).
- The client Omnia vendors, and the OpenAPI document (its version aside).

### Measured

- **Parity:** every recorded `/tokenize` body of Qwen2.5-14B-Instruct, Qwen3-0.6B and
  Phi-3.5-mini-instruct tokenised exactly as vLLM 0.16 (42 vectors), and four model families'
  templates render byte for byte as vLLM's own code; no shadow check differed live; predicted
  cached tokens within 1% of the engines' reported ones.
- **Two RTX A5000, two replicas of Qwen2.5-14B-Instruct-AWQ, a cache-pressure run** (0.18.0's
  approximate routing hits 0.27): local precise routing against approximate, hit rate +0.064,
  throughput +8%, TTFT p50 0.99× (bar 0.85×, missed); against 0.18's precise routing through
  `/tokenize`, TTFT p50 0.73×. `kv_overlap` at weight 2 cut a multi-turn workload's TTFT p50 by
  23% but lost the pressure run, so it is not on by default.
- **Laptop overhead rig:** N = 1 without KV events unchanged (+0 ms, CPU −2%); local tokenising
  adds 7.4 ms TTFT p50 against 13.8 ms for 0.18's engine call (no KV: 5.6 ms); a lane's answer
  0.19 ms p50 on an idle loop, about 1.7 ms on a busy one. The supervisor at N = 4: 174 µs of
  CPU a request without KV (0.18.0: 195 µs, −11%), 320 µs with every prompt keyed.

### Not in this release

- A credit fast path for gateway workers and binary `gateway.v1` frames (Q14 stays open), and
  forwarding tokens to the engines (Q11's rest).

### For contributors

- `core/home/tables.py` is a package (`document`, `devices`, `models`, `routing`, `cluster`),
  every name still imported from `omnia_infer.core.home.tables`.
- `replicas/tokens.py` is `prompts/engine.py` (`PromptTokenizer` is `EngineTokenizer`).
- C1 has one allow-listed module, `inference/serving/prompts/pool.py`; L17 keeps the prompts
  package to the stdlib, `core`, `client`, the KV keys and the router, and L9 keeps `tokenizers`
  and `jinja2` to `prompts/local.py` and `prompts/render.py`.
- `Scorer.of(settings)` builds a scorer for a profile; `Scorer.abstains(request, candidates,
  memory)` (it took the candidates alone).
- CI installs `.[dev,kv]` on every leg but Ubuntu with Python 3.10, which proves the suite passes
  without the extra. `scripts/record_templates.py` records the template vectors in a vLLM env.

## 0.18.0 (2026-12-12)

Gateway workers: omnia-infer can answer requests in several processes at once, so a server whose
one gateway process is the limit (many short concurrent requests) uses more of its cores. The
main process still decides every admission, so fair shares, quotas and the cache-aware routing
hold across all workers exactly as in one process. It is off until `[gateway] workers` (or
`serve --workers`) is above 1; with 1, the default, everything is byte for byte 0.17.0.

### Added

- **`[gateway] workers = N`** in `config.toml` (1 to 32, default 1) and **`serve --workers N`**
  (for one run; it wins over the file): above 1, `serve` becomes a supervisor that binds the
  public socket once and starts N `omnia-infer gateway` processes on it (POSIX: the socket
  inherited; Windows: `socket.share`). Each worker serves the `/v1` routes that reach a model
  and `/health` itself (auth, the tenant's quota door, parsing, tokenising, the send and the
  stream relay) and relays every other route to the supervisor unchanged. `serve` warns when N
  is above the CPU count less one.
- **Central admission** (D29): before each send a worker asks the supervisor (`Admit`), which
  runs one process's admission (resolve, start a replica, the router, the fair rooms, the
  saturation detector, the KV index); the worker then sends to the engine itself and releases
  the slot with the outcome. Refusals keep their status, body and `Retry-After`.
- **A worker's loss:** one that exits, or stops answering the supervisor's pings for 5 seconds,
  is started again after 1 second (doubling to 30 while it keeps failing); everything it held
  is released at once; only its own connections drop.
- **Metrics** (only with workers; the supervisor's `/metrics` sums every process's):
  `omnia_infer_gateway_workers{state}`, `omnia_infer_gateway_worker_restarts_total{reason}`,
  `omnia_infer_gateway_worker_requests_total{process}`, `omnia_infer_gateway_cpu_seconds{process}`,
  `omnia_infer_gateway_admit_seconds` and `omnia_infer_gateway_scrape_misses_total`.
- **The `gateway` command** (`omnia-infer gateway --worker-id … --channel …`), started by
  `serve` only; its contract is `contracts/omnia/gateway/v1/PROCESS.md`.

### Fixed

- **A burst of requests on free slots was refused** (`queue_full`) on Python 3.10 and 3.11
  (the deployment's): every request of the burst counted itself as waiting until the event
  loop ran it, so 17 requests arriving together filled a 16-deep room with every slot free
  (40 at once on 256 free slots refused 24; found by the live check, where 64 clients starting
  together met 7 or 8 refusals on 0.17.0 too). A free slot is now taken at once; on Python
  3.12 and later nothing changes.
- **A quota gate leasing from a ledger in another process** (the remote mode of D24, first used
  in production by gateway workers) sends one ledger call at a time and takes what it reports
  as spent before the call goes: two concurrent calls could report the same spending twice, or
  act on a slot count the other had changed, so a concurrency limit of 2 could admit 6. A single
  process (its in-process ledger) was never affected.

### Unchanged

- With `workers = 1`: every answer, header and `/metrics` line, byte for byte (a recorded 0.17.0
  session replayed as a golden), and the desktop.
- The client Omnia vendors, and the OpenAPI document (its version aside).

### Visible

- With `[engines.vllm] kv_events = true`, `GET /admin/routes` shows each replica's
  `kv_block_tokens` and `tokenize_path` (additive `routing.v1` fields a worker tokenises with).

### Measured

- **CPU ceiling** (a fake-engine rig on a shared Linux server, architecture §6.13): one process
  peaks at 216 req/s; 4 workers at 656 (3.0×), imbalance at most 1.16. The supervisor spends
  0.65–0.79 ms of CPU a request there (about 190 µs on a quiet laptop): over its 150 µs bar,
  the trigger for a credit fast path. An admit's round trip adds about 1.1 ms to TTFT p50 at 8
  clients (bar 0.5 ms, missed).
- **`workers = 1` against 0.17.0:** the same overhead on the fake-engine rig (TTFT added
  −0.02 ms at p50 on a laptop, −0.07 ms on the server; CPU within ±1.1%).
- **Two RTX A5000, Qwen2.5-14B-Instruct-AWQ, two replicas** (the median of three interleaved
  runs): `workers = 1` matches 0.17.0 (throughput within 2%, hit rate within 0.01); `workers =
  4` with 64 clients serves 1.33× the tokens a second with TTFT p50 102 ms against 346 ms, and
  is never slower on W0 or the cache-pressure run.
- **Chaos:** one of four workers killed under 64 clients: 3 requests failed (its own), it was
  back in 2.3 s, and every later request succeeded.

### Known issue

- **Windows, with workers:** a worker that crashes (or is ended from Task Manager) while it
  waits on the shared socket can leave that socket refusing every process's accept, fresh
  workers included, until omnia-infer is restarted: Python's Windows event loop gives up a
  listening socket on an accept error (`WinError 64`), which a killed sibling (and, more
  rarely, a client resetting a connection being accepted) causes. Reproduced on a Windows
  machine; a selector loop avoided it but stalled other connections. `serve` warns when workers are set on Windows; Linux and macOS are not
  affected. A per-connection handoff from the supervisor on Windows is the follow-up.

### Not in this release

- Late binding (one waiting room per model in front of the router): it would change what the
  saturation detector counts and so `workers = 1`'s answers.
- A lockout shared by the workers (each counts the wrong tokens it sees), gateways on other
  hosts, and rolling restarts of the workers.
- A credit fast path (workers admitting from slots the supervisor leases them) or binary
  frames: the measured supervisor cost meets their trigger (Q14).

### For contributors

- `omnia.gateway.v1` (`contracts/omnia/gateway/v1/gateway.proto`, its descriptor and
  `PROCESS.md`): one Connect-envelope stream per worker; `contracts/conformance/gateway/v1/`
  (messages, tolerant, invalid, envelope, scenarios recorded from the real supervisor);
  `tests/contracts/test_gateway_swap.py` runs a scripted worker (`OMNIA_INFER_GATEWAY_COMMAND`,
  a JSON argv prefix) against a real supervisor.
- `routing.v1`: `RouteReplica.kv_block_tokens` (9) and `tokenize_path` (10), additive.
- `server/bootstrap/gateway/` (`Gateway`, `SingleProcessGateway`, `MultiProcessGateway`,
  `GatewayWorkers`, `SharedListener`), `inference/serving/broker.py` (`AdmissionBroker`),
  `inference/serving/gateway/` (a worker's side), `server/services/gateway/`,
  `server/api/gateway_worker.py`, `core/envelope.py`, `core/telemetry/merge.py`;
  `ModelManager.admitted` / `WorkerPool.admitted` split admission from the send;
  `InferenceService` takes a `RequestResolver` and a `Forwarder`. L15 covers a worker's whole
  side; C1 the gateway's bootstrap.
- Tests: the byte-identity golden (`tests/fakes/identity.py`), a 500-case property test of the
  broker against the one-process oracle, a multi-process cluster test (slots, room refusals,
  fairness, quotas and cache hits across workers), chaos (a worker killed or fenced, a stream
  whose worker dies, the supervisor stopped or killed), the CPU-ceiling rig `tests/fakes/ceiling.py`; the suite now runs on Python 3.10
  without `asyncio.timeout`.

## 0.17.0 (2026-12-11)

Cache-aware routing, opt-in: for a vLLM model with several copies, omnia-infer can ask the copies
what their prompt caches hold, instead of remembering where it sent each prompt's start. On two
copies under real cache pressure it raised the cache hit rate from 0.47 to 0.51 and throughput
by 5%, but shortened the time to the first token by only 2%: the call that measures each prompt
costs most of what it saves. It is off until `[engines.vllm] kv_events = true`; without it
nothing changes.

### Added

- **`[engines.vllm] kv_events = true`:** for a vLLM model with `[replicas."<id>"] max` above 1,
  each copy publishes its prefix cache's changes (vLLM's KV events, over ZeroMQ on a loopback
  port of its own), its agent relays them as `omnia.kv.v1`, and the router reads what each copy
  really holds (D25): before routing, one copy's own `/tokenize` measures the prompt (D26,
  within 100 ms, else the route is as before), the prompt's blocks held count by their tier,
  and a burst sharing a new prompt start follows the first pick for 10 s before the copy says it
  stored it. The engine also reports each prompt's cached tokens in its usage
  (`prompt_tokens_details`).
- **`[engines.vllm] kv_cpu_gib`:** a CPU tier for a vLLM model's KV cache (vLLM's native
  offloading); a copy does not start where the host has less RAM free.
- **The router scorer `kv_room`:** prefers a copy with more of its KV cache free (the engine's
  own gauge); registered, weight 0 unless a profile names it.
- **Metrics** (only once a copy publishes KV events): `omnia_infer_kv_events_total{model,kind}`,
  `omnia_infer_kv_index_blocks{model}`, `omnia_infer_router_prefix_blocks_total`,
  `omnia_infer_router_tokenize_total{model,outcome}`, `omnia_infer_router_tokenize_seconds`,
  and, side by side for each request whose engine reports them,
  `omnia_infer_router_cached_tokens_total{model,source}` (`predicted`, `reported`) with
  `omnia_infer_router_prompt_tokens_total`.
- **`bench --conversations N --turns T --turn-chars C`:** multi-turn chats that grow turn by
  turn; the summary carries `cache_hit_rate` when the engine reports cached tokens.
- **`fake-engine --kv-blocks N --kv-events ENDPOINT --block-tokens B --prefill-ms-per-token F`**
  and `POST /tokenize`: a fake prefix cache that publishes vLLM's events (tests).

### Unchanged

- Without `kv_events = true`: every route, byte for byte (the decision vectors and oracle tests
  pass unchanged), vLLM's command line, the ports and processes, and `/metrics`. The desktop and
  llama.cpp are unchanged whatever is set.
- The client Omnia vendors, and the OpenAPI document (its version aside).

### Visible

- With `kv_events = true`: vLLM starts with `--enable-prefix-caching`,
  `--enable-prompt-tokens-details` and `--kv-events-config`, and its replies' usage carries
  `prompt_tokens_details.cached_tokens`.

### Measured (two RTX A5000, Qwen2.5-14B-Instruct-AWQ, the median of three A/B runs)

- Under cache pressure (160 shared prompts of 10,000 characters, about 3× the two copies' KV
  cache, 32 clients): hit rate 0.467 → 0.509, TTFT p50 4167 → 4079 ms, p99 7.56 → 7.58 s,
  throughput 280 → 293 tok/s, no error. The bar (hit +0.05, TTFT p50 ≤ 0.85×) was missed, hence
  opt-in. The first run's workload (64 prompts of 6,000 characters) had no pressure (about 98%
  of each prompt cached) and showed nothing either way.
- The router's predicted cached tokens were within 0.8% of the engines' reported ones.
- With no shared prompt: 977 → 969 tok/s (−0.8%), TTFT p50 66.7 → 69.5 ms, within the bar
  (±2%, +3 ms).
- The `/tokenize` call: about 21 ms a request on the server; on fake engines 5.7 ms p50,
  14.5 ms p99, and twice the gateway's CPU per request: architecture §6.13's trigger is met, and
  a tokenizer in the gateway's own processes is the next step.

### Not in this release

- The disk tier (LMCache, a compiled package), and placement that plans for the CPU tier's RAM.
- Tenant salts: the cache stays shared across tenants, as it is inside the engine.
- A capacity-aware memory for llama.cpp and MLX (they publish no events), and SGLang.
- A tokenizer in the gateway, and relaying the KV index to gateway processes (0.18).

### For contributors

- `omnia.kv.v1` (`contracts/omnia/kv/v1/kv.proto` and its descriptor): `Publish`, on both
  control listeners; `contracts/conformance/kv/v1/` (messages, tolerant, invalid, keys, render,
  tokenizer recorded live, streams); `contracts/conformance/engine/v1/kv_events/vllm-0.16.0/`
  (synthetic streams and one recorded live); the decision vectors `kv_room.jsonl` and
  `kv_prefix.jsonl`.
- `agent.v1`: `EngineKvEvents`, `KvEventFormat`, `WorkerLaunch.kv_events` (8) and `host_mib`
  (9), additive; `PROCESS.md` says what an agent does with them.
- `inference/engines/kv/` (keys, events, MessagePack and ZMTP 3.0 on the standard library,
  batches, source), `inference/agents/kv_relay.py`, `inference/serving/kv_feed.py`,
  `routing/kv_index.py`, `routing/scorers/kv_room.py`, `replicas/tokens.py`,
  `commands/node/fake_cache.py`; `UsageTap(request_bytes, ends=[...])` replaces
  `UsageTap(admission, request_bytes)`; L15 covers `kv_feed`.
- A deterministic simulation of two fake engines' caches and their events: the engines' index
  finds a copy that survived uneven eviction where the router's memory misses it, and over
  seeded workloads precise routing is never worse; property tests of the index and of the relay
  mirroring a fake cache through real ZMTP; `tests/fakes/overhead.py --kv`.

## 0.16.0 (2026-12-11)

Tenancy: several clients can share one server fairly. With a `[tenants]` table each client
(a tenant: a token, or a group of tokens) gets its fair turn on a busy model, optional limits
(requests and tokens a minute, tokens a day, requests at once, the models it may use) and a
priority class, and narrower tokens can be issued. Without the table nothing changes.

### Added

- **`[tenants]` in `config.toml`:** every tenant's defaults, and `[tenants."<name>"]` one
  tenant's own keys laid over them: `weight`, `priority` (`high`, `normal`, `low`),
  `requests_per_minute`, `tokens_per_minute`, `tokens_per_day` (a UTC day), `concurrent` and
  `models` (globs). The table being there at `serve`'s start turns tenancy on; an empty one gives
  fair turns and per-tenant metrics with no limits.
- **Fair waiting rooms:** a busy model serves tenants in proportion to their weights, higher
  priority classes first; when its waiting places are full, a tenant under its share (or of a
  higher class) takes the youngest place of the tenant most over its own, answered `429
  queue_full` with `reason: "fair_share"` and `Retry-After: 5`. A streamed reply keeps its
  place among the model's running requests until its last chunk, so a busy tenant's streams
  cannot queue up inside the engine ahead of everyone else.
- **`omnia-infer token issue|adopt --scope P --tenant T`** and **`token set <name> [--scope
  P]... [--tenant T]`**: a token's scopes (`use`, `admin`, or the permissions `infer.text`,
  `infer.audio`, `infer.image`, `infer.embeddings`, `models.read`, `models.operate`,
  `models.manage`, `cluster.admin`) and the tenant it belongs to (by default its own name);
  `token list` shows a token's tenant when it has one.
- **The error code `rate_limited`** (429, with `tenant`, `limit` and `Retry-After`): a tenant
  over one of its limits. The client knows it (`ErrorCode.RATE_LIMITED`, one of the codes that
  carry `Retry-After`).
- **`/admin/tenants`** (`cluster.admin`): `GET /admin/tenants[/{name}]` shows each tenant's
  terms, tokens, what it has left now and its usage per UTC day; `PUT` and `DELETE
  /admin/tenants/{name}` change or drop a tenant's own terms, live (written to `config.toml`).
- **With `[tenants]`:** `omnia_infer_tenant_requests_total{tenant,decision}`,
  `omnia_infer_tenant_tokens_total{tenant,kind,source}`,
  `omnia_infer_tenant_request_seconds{tenant}`, `omnia_infer_tenant_first_chunk_seconds{tenant}`
  and `omnia_infer_tenant_requests_in_flight{tenant}`; with `--agents per-gpu` too,
  `omnia_infer_quota_leases_total{outcome}` and `omnia_infer_quota_slots_held{tenant}`. The
  access line names the tenant (`for <tenant>`, a `tenant` field).
- **`state/usage.json`:** each tenant's usage per UTC day, the last 31 days, kept across
  restarts (only with `[tenants]`).
- A guide: [sharing one server fairly](docs/guidance/sharing.md).

### Unchanged without `[tenants]`

- Every request's path, byte for byte: the same first-come waiting rooms, no quota check, the
  same answers and error bodies, the same access line.
- `/metrics`: the same families and values as 0.15 (a test pins it).
- `tokens.json`: a token issued with no new flag is written exactly as before; every existing
  token keeps exactly its rights (`use` and `admin` grant what they granted).
- Every routing decision (the 0.15 decision vectors and oracle test pass unchanged), the route
  table's goldens, and the client Omnia vendors (one new error code constant). The OpenAPI
  document gains the four `/admin/tenants` operations and its version.

### Not in this release

- A shared per-model waiting room (late binding), a tenant-aware saturation detector, moving
  admission out of `WorkerPool`, and gateway worker processes with a production lease client
  (0.18).
- Fair shares weighted by tokens or slot-seconds; preempting a running request; passing a
  priority to the engine.
- Filtering `/v1/models` per tenant; a tenant's own usage endpoint; `x-ratelimit-*` headers.
- Tenant salts for the prefix memory and the KV index (0.17).

### For contributors

- `omnia.quota.v1` (`contracts/omnia/quota/v1/quota.proto` and its descriptor): a gateway's
  `Lease` of its tenants' allowances, served on the run secret's control listener with
  `[tenants]`. `omnia.routing.v1` gains `AdmissionLimits.fair_queuing` (additive).
- `contracts/conformance/quota/v1/`: golden, tolerant and invalid vectors, the ledger's
  scenarios on a fake clock, and the gateway process contract with its swap test: two gateway
  processes on one ledger (`OMNIA_INFER_QUOTA_GATEWAY_COMMAND`, test only).
- `inference/serving/quota/` (the gateway's side: `QuotaGate`, the messages, buckets, usage),
  `inference/serving/ledger.py` (`QuotaLedger`), `replicas/fairness.py` (SFQ, displacement),
  `server/services/tenancy/` (tokens moved here; `TenantService`, `UsageBooks`,
  `TenantMetrics`), `core/home/tenants.py`; `NodesRouter` moves into `routes/admin/control.py`.
  `InferenceService.call` returns a `Forwarded` (the reply, its worker and a stream's usage tap).
- Layer rule L16 (the quota side and fair admission are pure) and L15 extended (the gateway
  never imports the ledger); property tests of SFQ's bound, starvation, a FIFO oracle,
  displacement and work conservation, and of the ledger with one exact and several remote
  gates; a noisy-neighbour load test on `fake-engine`; `tests/fakes/overhead.py --tenants N`.
- Architecture D22 (tenants are token groups), D23 (fair admission per room) and D24 (quotas
  are leases from the coordinator).

## 0.15.0 (2026-12-11)

The route-table seam: the gateway now chooses a replica from a route table the coordinator
publishes, the first step toward gateways in processes of their own. Nothing changes for a
client or a desktop: every routing decision is the same, byte for byte.

### Added

- **`GET /admin/routes`** (admin tokens): the route table now, every model and mode with its
  replicas in order (their state, machine, device and the engine's last load figures), its
  routing profile and its admission limits.
- **`bench --baseline-url URL`:** the same plan runs first against `URL` (the engine behind the
  gateway, say), then against `--url`, and an `overhead` line says what the gateway adds to TTFT
  (p50, p99) and to E2E (p99), and whether that is over 10 ms or 5 % of p99 TTFT.
- **With `serve --agents per-gpu`:** `omnia_infer_route_table_watches_total{outcome}`,
  `omnia_infer_route_table_watchers` and `omnia_infer_route_table_version`.

### Unchanged

- Which replica each request goes to, and why (`omnia_infer_router_picks_total`): the same
  decisions as 0.14, proven by an oracle property test and by the routing decision vectors.
- `serve` with no flags: the same processes, ports, requests and `/metrics`, byte for byte.
- Every client route, error code and body; the client Omnia vendors. The OpenAPI document
  gains `/admin/routes` and its version.

### Not in this release

- Everything planned for 0.14.1 (fetching and preparing models on a machine from the gateway, a
  peer cache, locality, a flakiness score, the full engine suite), but the engine gauge vectors.
- The coordinator's `Ensure` and `ReportLoad` calls, and gateway worker processes (0.18).

### For contributors

- `omnia.routing.v1` (`contracts/omnia/routing/v1/routing.proto` and its descriptor): the route
  table's messages and its `Watch` long-poll, served on the run secret's control listener.
- `contracts/conformance/routing/v1/`: golden, tolerant and invalid vectors; request vectors
  (the canonical prompt text) and decision vectors (every reason, saturation, no profile, the
  fallback, draining, a replaced table); the reader process contract, and its swap test with a
  reader in its own process (`OMNIA_INFER_ROUTE_READER_COMMAND`, test only).
- `contracts/conformance/engine/v1/gauges/`: the engine gauge vectors (from 0.14.1's list).
- `ProtoJson` moves to `core/wire.py`; `routing/table/` (the messages, `RouteTableSource`),
  `routing/chooser.py` (`RouteChooser`) and `serving/publisher.py` (`RoutePublisher`); a pool
  takes its routing settings, not a router. Layer rule L15: the router, the `/v1` service and its
  routes never import the coordinator, placement or the agents.
- `tests/fakes/overhead.py`: the gateway's overhead rig over `fake-engine`.
- 0.14's review notes: the cluster tests' own timeout, their macOS skip on CI only, two guide
  fixes, and the privacy guard reads every file that is not UTF-8 text as a binary.
- Architecture D20 (the route table) and D21 (routing decisions are a contract).

## 0.14.0 (2026-12-10)

Remote agents (phase 3): a gateway can run models on other GPU machines. Each machine runs
`omnia-infer agent`, which joins the gateway over TLS with a token of its own and serves its
models through a small proxy; the gateway places models on every machine's GPUs as it places
them on its own. `serve` without `[nodes]` is exactly 0.13.

### Added

- **Other machines' agents.** `[nodes] listen` in `config.toml` opens a second listener, with
  TLS, where other machines' agents join. On each such machine: `omnia-infer agent --coordinator
  https://<gateway>:<port> --agent-id <name> --slice nvidia --data-listen 0.0.0.0:<port>
  --data-url https://<machine>:<port> --tls-cert ... --tls-key ... --ca ...`. Its GPUs show up on
  the gateway as `<name>/nvidia:0`, and a model is placed on them only if that machine has its
  engine prepared and its weights fetched (`omnia-infer models prepare|fetch` there). A model
  counts as installed when the gateway or any joined machine holds it.
- **`serve --agents none`:** a gateway with no agents of its own, only other machines'.
  `--agents per-gpu` with `[nodes]` serves both.
- **Node tokens:** `omnia-infer token issue <name> --node` (also `list`, `revoke`, `rotate`
  with `--node`); `token rotate <name> [--grace-minutes 10]` for any token: the old one keeps
  working for the grace period. A node agent reads its token from `OMNIA_INFER_AGENT_SECRET` or
  `--token-file`, read again after a refusal, so a rotation needs no restart.
- **Losing a machine:** a machine whose reports stop (killed, or cut off) is lost after one
  lease (5 seconds, `[nodes] lease_seconds`); one whose proxy cannot be connected to three
  times in a row (each try bounded by a 5-second connect timeout) is lost then. Its models start
  again on another machine that holds them; requests not yet sent are sent again, only those
  already being answered are lost. A machine cut off from its gateway stops its models after
  three leases and keeps trying to join (it never exits); on Linux it ends at its next start
  any model process its last run left behind.
- **`GET /admin/nodes`** (admin tokens): each machine's state, version, platform, devices,
  models running and what it holds installed.
- **Metrics, with `[nodes]` only:** `omnia_infer_node_up{node}`,
  `omnia_infer_node_report_age_seconds{node}`, `omnia_infer_node_replicas{node}`;
  `omnia_infer_agent_losses_total` counts machines too, with the reasons `unreachable` and
  `revoked`.

### Security

- TLS both ways: the agent checks the gateway's certificate (`--ca`), the gateway checks each
  machine's (`[nodes] ca`). Plain HTTP only between loopback addresses.
- A node token, stored as a hash in its own file (`state/node_tokens.json`), lets a machine join
  under its own name and nothing else: never `/v1` or `/admin`. A client's token never joins.
- The gateway reaches a machine's proxy with a token new at every registration; model processes
  still listen only on 127.0.0.1 of their own machine.
- A caller's credentials (`Authorization`, `Cookie`, `X-Api-Key`, in any letter case) never
  leave the gateway: not to another machine, and no longer to a model on this one either (it
  never used them). A request to a machine's proxy carries exactly one `Authorization`, the
  machine's data token, and the proxy refuses one that carries two.

### Unchanged

- `serve` without `[nodes]` (with or without `--agents per-gpu`): the same processes, ports,
  requests and `/metrics`, byte for byte.
- Every client route, error code and body; the client Omnia vendors. `/admin/status` keeps its
  shape (a replica's `device` reads `<name>/nvidia:0` on another machine). The OpenAPI document
  gains `/admin/nodes` and its version.

### Not in this release

- Fetching and preparing models on a machine from the gateway (each machine is installed by
  hand); fetching from a peer; preferring a machine that already has the weights; a flakiness
  score (all planned for 0.14.1).
- Adopting a machine's running models after a reconnect; machines of another OS, GPU family or
  minor version; mutual TLS; a data path through NAT.

### For contributors

- Agent protocol v1, additively: `Device.node`, `Snapshot.installed` (`Installed`,
  `InstalledEngine`), `Registration.data_url`/`platform`, `Lease.data_token`,
  `REASON_CODE_PORT_IN_USE`; regenerated goldens, a tolerant 0.13 registration, five node
  scenarios (a header line names their credentials and terms). `PROCESS.md` adds the node agent's
  flags, its data port, host-neutral launches and its orphan sweep.
- `tests/fakes/nodes.py`: a cluster of "machines" on one box over TLS (`trustme`, a dev
  dependency), with nine failure scenarios; the swap test gains a node leg.
- Architecture D18 (node identity and transport) and D19 (`max_gpus` is a cluster-wide cap).

## 0.13.1 (2026-12-10)

A fix release: a model with several replicas refuses a request only when all of them are full.

### Fixed

- **`503 queue_full` while a replica still had room.** Each replica keeps its own waiting room
  (16 deep), and the router could choose a replica whose room was full: with one prompt shared
  by every request, the `prefix` scorer kept sending requests to the replica that first saw it,
  and `balanced` allowed that while its load stayed within a few requests of the other's. Under
  heavy load (about 48 clients over 2 replicas) a few requests were refused while the other
  replica's room had space. Now the router never chooses a replica whose waiting room is full
  while another has room, whatever the `[routing]` profile, so `queue_full` means the model's
  whole capacity is in use. Such a decision counts the reason `room` in
  `omnia_infer_router_picks_total`. The saturation detector still judges every replica.
- **Engine gauges:** an agent reads its engines' load through one HTTP client, not a new one per
  heartbeat; an engine run that says its gauges path is not there (`404`, or `501` from a
  llama.cpp started with `--no-slots`) is logged once and not asked again, and its load stays
  unknown. A launch that names gauges of its own keeps them.
- A model's router no longer reads the request at a cold start, where it is not routed.
- A `KeyError` raised inside a router plugin is no longer reported as an unknown plugin name.

### Unchanged

- A model with one replica (`[replicas."<id>"] max = 1`, the default): no router, the same
  behaviour.
- Every route, error code and body; the OpenAPI document changes only in its version. The
  config keys, the client Omnia vendors and the agent protocol.

### For contributors

- `Candidate.queue_full` and `RequestQueue.full`; architecture D17 records why the rooms stay
  per replica (a shared per-model room waits for the flow-control work).
- A module declares no `__all__` of its own (its package's says what is public; checked as S8); the layer check
  L13 names a relative import as one; CONTRIBUTING's merging exemptions name the router plugins.

## 0.13.0 (2026-12-09)

Agents on localhost (phase 2): with `serve --agents per-gpu`, each GPU, and the CPU, gets a
process of its own that starts, watches and stops the models on it. If one of them dies, its
models move to another GPU at once. `serve` without the flag is unchanged.

### Added

- **`serve --agents per-gpu`:** one agent process per GPU and one for the CPU on this machine.
  Each starts, watches and stops the models on its own device. The gateway places models across
  them as it always has: packing, the GPU limit, unloading idle models, and waiting its turn.
  Before it starts a model, an agent looks at its device itself and refuses rather than
  overcommit (another user's GPU, or too little free memory for what the launch holds).
- **If an agent process dies or stops answering, its models move to another GPU at once.** The
  move begins within its 5-second lease, or immediately when the process is seen to exit.
  Requests waiting for that model are sent again rather than failed; only requests already
  being answered are lost. The agent is started again (after 5 seconds, doubling to 60 while it
  keeps failing), and its GPU comes back. An agent that stays unreachable but alive for three
  leases is stopped and started again; an agent that cannot reach its gateway for three leases
  stops its models and exits.
- **`serve --gpus 0,2`:** use only these GPUs, in either mode. An index the machine does not
  have stops `serve` at start with a `config` error.
- **`omnia-infer agent`:** the agent process, started by `serve` with a secret made for each run
  in `OMNIA_INFER_AGENT_SECRET` (read and removed from its environment, never in its command
  line). Exit codes: 0 stopped, 2 refused.
- **`omnia-infer fake-engine`:** an engine with no model behind it (deterministic tokens at a
  set rate, vLLM's load gauges), for tests and conformance runs. It is never in the catalog.
- **Metrics, `per-gpu` only:** `omnia_infer_agents{state}` (live or lost) and
  `omnia_infer_agent_losses_total{agent,reason}` (`lease`, `exited`, `replaced`, `fenced`).

### Security

- Agents talk to the gateway only on a loopback-only port of their own, with a secret made
  fresh for each run and compared in constant time. Nothing new listens off this machine, the
  public API gains no route, and agents open no port at all.

### Changed

- **`bench` sends its requests from one asyncio loop** instead of a thread per client (the
  concurrency policy: no threads in a load generator). Its flags, its output and Ctrl+C's
  partial summary are the same; under the test's fixed clock it prints the same bytes.

### Unchanged

- `serve` without `--agents`: one process, the same behaviour, ports, `/metrics` and files.
- Every route, error code and body; the OpenAPI document changes only in its version.
- The client Omnia vendors, the config keys, and the engines' command lines.

### Not in this release

- Agents on other hosts, node tokens, TLS, and the agent's data proxy (0.14). On one host,
  requests go straight to each model's loopback port, as before.
- Adopting a returning agent's models: it is told to stop them, and they start again elsewhere
  or on it.
- Drain on the wire, delta heartbeats, and the engines' own load figures in routing.

### For contributors

- **The agent protocol v1 is a schema:** `contracts/omnia/agent/v1/agent.proto` (proto3), its
  descriptor set checked in, proto3 JSON over HTTP/1.1 on Connect-style paths
  (`POST /omnia.agent.v1.AgentControl/Register`, `Report`, `PollCommands`). The Python side keeps
  frozen dataclasses (`inference/agents/protocol.py`) written by `ProtoJson`
  (`inference/agents/wire.py`), and `tests/contracts/` checks them against the descriptor, the
  golden encodings, tolerant and invalid inputs, and coordinator scenarios in
  `contracts/conformance/agent/v1/`. `PROCESS.md` there is the agent process's contract.
- **The swap test:** `tests/contracts/test_agent_swap.py` runs the agent-side suite against any
  executable named by `OMNIA_INFER_AGENT_COMMAND` (a JSON argv prefix, test only); omnia-infer's
  own agent passes it as an external process on Linux, macOS and Windows.
- New packages `inference/agents/coordinator/` (`AgentDirectory`, `AgentSession`, `RemoteRun`,
  `RemoteAgent`, `AgentFleet`, `AgentMetrics`) and `inference/agents/host/` (`AgentRuntime`,
  `CoordinatorLink`, `ReplicaBook`), which never import each other (layer rule L14);
  `SupervisingAgent` under both `LocalAgent` and `RemoteAgent`, whose contract suite now runs
  over both.
- `Worker.load(host=...)` runs a replica on an agent process; `WorkerPool(resend_unsent=True)`
  and `WorkerPool.revive()`; `ModelManager(agent_factory=...)` and `ModelManager.revive()`.
- A fake-engine cluster in CI kills, pauses and cuts off agents, and checks each outcome.
- The concurrency policy is in CONTRIBUTING, and its checkable half is a rule (C1): no thread
  or process pool on the gateway's hot path or in its control loops.

## 0.12.0 (2026-12-09)

The router pipeline: with several copies of one model, each request goes to the copy most likely
to answer it fastest. A model with one copy, which is every desktop and Omnia's own server, is
unchanged.

### Added

- **Requests spread smarter over several copies of one model** (only with `[replicas."<id>"]
  max` above 1). Each request goes to the copy most likely to hold the start of its prompt in
  its cache already (approximate prefix affinity: the gateway remembers which prompt starts it
  sent where), or to the copy that answered its conversation last (`X-Session-Id`, or the OpenAI
  `user` field, kept 10 minutes). Both are weighed against the requests each copy has under way,
  and a copy never takes a request it would have to queue while another has room.
- **`[routing]` and `[routing."<id>"]` in `config.toml`**: `filters` (`free_slot`, `balanced`),
  `scorers` with their weights (`prefix`, `session`, `load`), `picker` (`max_score`,
  `round_robin`), `saturation` and `saturation_waiting`. Every name is a registered plugin.
- **A saturation detector.** When every copy has `saturation_waiting` (8) requests waiting for a
  slot, it counts and logs it (`saturation = "shadow"`, the default). With
  `saturation = "enforce"` it answers **429** with the code `queue_full`, `reason: "saturated"`
  and `Retry-After`.
- **Metrics:** `omnia_infer_router_picks_total{reason}`,
  `omnia_infer_router_prefix_chunks_total{outcome}` (the router's predicted prefix hits; the
  ratio is matched / (matched + missed)) and `omnia_infer_router_saturated_total{action}`.
- **`bench --shared-prefix CHARS --prefix-groups N`:** each request starts with one of N long
  system prompts, chosen in a fixed pseudo-random order, to measure cache-aware routing.

### Changed

- With several copies, the default is no longer "the fewest requests under way". To restore it
  for a model: `[routing."<id>"] filters = []` and `scorers = { load = 1.0 }`.
- A `[routing]` entry that cannot run stops `serve` at start with a `config` error.

### Unchanged

- A model with one copy: no request is parsed for routing and no new series appears (only the
  three metrics' `# HELP` and `# TYPE` lines).
- Every route, error body and code, and the client Omnia vendors (`queue_full` was already
  known; the `429` comes only with `enforce`). The engines' command lines, the other config
  keys, and the environment variables. The OpenAPI document changes only in its version.

### Not in this release

- Saturation on engine signals (KV use, the engine's own queue): with the agents' heartbeats in
  0.13.
- Precise prefix routing from vLLM KV events (0.17); priorities and fairness (0.16).
- Random tie-breaking: ties go to the first copy, as before.

### For contributors

- New package `inference/serving/routing/`: `Router` (filters, then weighted scorers, then a
  picker), `RouteRequest`, `AffinityMemory`, `SaturationDetector`, and the plugins in
  `filters/`, `scorers/` and `pickers/`, each registered with `@register_filter`,
  `@register_scorer` or `@register_picker`. It imports only the stdlib, `core`, `client` and
  itself (new layer rule L13).
- `Worker.generation` counts launches; the router keys what it remembers by
  `<replica id>/<generation>`.
- A CI test simulates two replicas' prefix caches under the bench's shared-prefix workload and
  checks the default profile beats round robin.

## 0.11.0 (2026-12-09)

The agent seam, phase 1: the server places and starts models through a node-agent interface,
with the agent in the same process. Nothing to do when upgrading.

### Changed

Internal; the rules are those of 0.8 to 0.10.

- **Placement goes through a node agent.** An in-process "local" agent owns this machine's
  devices and model processes. Placement reads the devices and the running models from the
  agent's reports, and asks the agent to load, unload and drain them.
- **Engines declare where they publish their load**: vLLM's Prometheus gauges, and llama.cpp's
  slots. The agent reads them in one shape (requests running, requests waiting, KV cache use),
  each one "unknown" when the engine does not say. Nothing shows them yet. The load the gateway
  counts itself, which `/metrics` and the replica choice use, is unchanged.
- This prepares agents in separate processes (0.13).

### Unchanged

- The HTTP API (`/v1`, `/admin`, `/metrics`, `/health`), the error codes, the config, the
  commands and their flags, the engines' command lines, and the client Omnia vendors. The
  OpenAPI document changes only in its version.
- `/admin/status` does not name the agent yet; that comes with `serve --agents` in 0.13.

### Not in this release

- The idle reaper and `/admin/stop` still stop models directly; they move with agents as
  processes.
- The agent's own free-memory check before a start.
- Replica failure events.

### For contributors

- New unit `inference/agents/` (layer 2, beside the engines): the `NodeAgent` interface, its
  messages (frozen dataclasses that `Codec` round-trips) and `LocalAgent`. It imports only
  `core`, `devices` and `inference.engines`, and only `ModelManager` names `LocalAgent` (new
  layer rule L12).
- `tests/fakes/`: a fake engine server (in a thread, or as a real process), a `FakeEngine` that
  launches it, and a `FakeAgent`. A contract suite runs over every agent.
- Every existing placement and serving test passes unchanged through the agent, and the probe
  is read as often as in 0.10.

## 0.10.1 (2026-12-09)

The review notes left on 0.9.0 and 0.10.0, and the architecture document brought up to date.

### Changed

- **`GET /admin/status` shows a replica's `argv` to an admin token only.** The command holds the
  server's own paths (its home, the engine's interpreter, the weights); any other token gets the
  field empty, as for a replica that does not run. The field stays, so older clients, Omnia's
  vendored one included, are unaffected.
- **An exception no handler takes is answered by the gateway**: `500` with the new error code
  `internal_error` (additive), the request's `X-Request-Id`, and the id in the message; the
  traceback is logged under that id. Before, Starlette answered a plain-text 500 with no id.
- A `/health` or `/metrics` request whose caller left before it was answered is logged at DEBUG
  like an answered one, so a flaky link does not fill the log; a refused one stays at INFO.

### Fixed

- **vLLM's `--max-num-seqs=N`** (the `=` form) in a model's arguments is read, so the gateway
  admits what the engine batches; when it is given twice the last one counts, as vLLM reads it.
  llama.cpp's `-np`/`--parallel` need no such change: llama-server refuses the `=` form.
- **Two secret flags in a row** in a launch command no longer show the second one's value in
  `/admin/status`: both values are `***`.
- **Scale-out waits its whole window after an eviction.** A pool at its `max` replicas kept the
  time it became full, so once placement unloaded one of its replicas, a new one started at the
  next full request instead of after 10 s.
- **A spare replica no longer stalls a load that drains its pool.** A spare waiting for its seat
  counted as starting, so the pool never went idle while the load that drained it held
  placement's turn, and both waited until their 300 s ran out. Draining now gives up a spare that
  has no seat yet (one already started goes on).
- `omnia-infer bench --prompt-file` naming a file it cannot read is a usage mistake (`usage`,
  exit 2), not `failed`.
- A second `ModelManager` on one set of serving metrics adds its load to the same gauges instead
  of failing on a duplicate metric, and a gauge given one label set twice renders it once, summed
  (Prometheus refuses a whole scrape holding a duplicate).

### For contributors

- `core.home` no longer imports `core.telemetry`: the `[logging] format` values live beside the
  other config tables (`LOG_FORMATS`), and a test keeps the two lists equal.
- Ruff checks line length (`E501`, 100 columns); every line over it is wrapped.
- New tests for each fix, plus `bench --duration` end to end, the `NaN`/`±Inf` rendering of a
  metric, and a traceback in the text log format.

### Left as they are

- The request id the gateway forwards to vLLM may be a client's own, reused across requests. The
  pinned vLLM (0.16) makes every id unique inside the engine by adding a random suffix, so two
  requests with one id do not collide.
- A carriage return in a metric label value is not escaped: the Prometheus text format defines
  only `\\`, `\"` and `\n`, and no label holds client text.
- `bench` drains at most 8 lines after `[DONE]` and does not bound that by time; `ended` is
  taken first, so a server that stalls there delays the client thread, never a measurement.

## 0.10.0 (2026-12-09)

### Added

- **Engines declare how they batch** (`none`, `slots`, `continuous`), and the gateway admits up
  to each engine's own limit: llama.cpp's `-np` slots (also when given in its `extra_args` or
  server arguments), and vLLM's `--max-num-seqs`. Non-streamed vLLM requests used to run one at
  a time; they now run together. Streamed replies are unchanged (they were never held at the
  gateway).
- **`[replicas."<model id>"] max`** (default 1), for any kind of model, hand `[[models]]` ones
  included. On a server whose `max_gpus` is above 1, a model whose replicas stay full for 10 s
  gets another replica on a free GPU, never by unloading anything; with `max_gpus = 1` a second
  replica never starts. Requests go to the replica with the fewest requests in flight, as the
  gateway counts them (streams included). A `[replicas]` table that cannot be read stops `serve`
  at start with the `config` error. The placement metric gains the step `scale_out`
  (`omnia_infer_placements_total{step="scale_out"}`).
- **`GET /admin/status`**: each model and mode lists its `replicas`: device, port,
  running/starting, requests in flight, and the exact argv it was started with, secrets masked
  (`--api-key`, `--hf-token`/`-hft`, `--token`; the environment is never shown). The change is
  additive, so older clients are unaffected.

### Fixed

- **vLLM's place on its GPU is counted as what it really holds**: its `gpu_memory_utilization`
  share of the card, not its declared weights. A llama.cpp request on a card holding vLLM now
  unloads it (idle) or waits for it to finish (busy), instead of answering `engine_busy`.
  Nothing is packed beside a vLLM that is still starting.

### Changed

- **vLLM is always started with `--max-num-seqs`**: 256 unless `[context."<id>"] parallel` or
  its `extra_args` say otherwise. vLLM's own default on 70 GB+ cards is higher; raise `parallel`
  there.

### Not in this release

- Sleep before unload: vLLM's sleep endpoints are development-mode only, and placement would
  have to count a sleeping replica's system memory.
- SGLang: a new engine needs a lock file, catalog variants and a live check.
- Both are planned for a later 0.10.x or 0.11.

## 0.9.0 (2026-12-09)

### Added

- **`GET /metrics`: the server's metrics in the Prometheus text format (0.0.4)**, to any valid
  token (scope `use`; never without one: behind a tunnel every caller looks local). A new row in
  the scope table; nothing else in `/v1` or `/admin` changes.
  - `omnia_infer_requests_total{route,method,status,model,mode}` and
    `omnia_infer_request_seconds{route,model,mode}` (arrival to the response's headers);
  - `omnia_infer_first_chunk_seconds{model,mode}` and
    `omnia_infer_stream_seconds{model,mode,outcome}` (`completed` or `disconnected`) for a
    streamed reply;
  - `omnia_infer_queue_wait_seconds{model,mode,stage}`: `door` (held while a model drains),
    `load` (waiting for its start), `slot` (waiting for a free slot);
  - `omnia_infer_loads_total{model,mode,outcome}` (`ok`, `out_of_memory`, `failed`,
    `cancelled`) and `omnia_infer_load_seconds{model,mode}` (successful loads, launch to
    healthy);
  - `omnia_infer_placements_total{probe,step}` (`cpu`, `best_fit`, `new_gpu`, `after_unload`,
    `offload`, `after_drain`: placement's steps a to e) and
    `omnia_infer_placement_wait_seconds{probe}`;
  - `omnia_infer_refusals_total{model,mode,code}` (`queue_full`, `model_not_ready`,
    `gpu_unavailable`, `engine_busy`);
  - read at each scrape from the gateway's own pools:
    `omnia_infer_requests_in_flight{model,mode}`, `omnia_infer_requests_waiting{model,mode}` and
    `omnia_infer_replicas{model,mode,state}` (`running`, `starting`);
  - `omnia_infer_build_info{version}`.

  A label is only ever a route template (`unmatched` for no route), one of the usual HTTP methods
  (`other` for any else), a resolved model id and mode, a status or one of the words above:
  never a token's name, an address, a prompt or a raw path.
- **`X-Request-Id` end to end.** A client's own id is kept when it is 1 to 128 of
  `[A-Za-z0-9._:-]`, otherwise one is made up (never refused). It is echoed on every response,
  the guard's 401, 403 and 429 included; forwarded to the engine in place of the client's
  (vLLM adopts it as its own request id; llama.cpp and the stdlib workers ignore it); and ends
  every log line written while the request is served, a model start it caused included.
- **JSON-lines logs**: `[logging] format = "json"` in `config.toml`, or
  `OMNIA_INFER_LOG_FORMAT=json` (it takes precedence). Each line is one ASCII JSON object, keys
  sorted: `ts`, `level`, `logger`, `message`, `request_id` inside a request, `exc` for an
  exception, and the access line's fields. `text` stays the default. Anything else stops `serve`
  at start with the `config` error (exit 1); no other command reads it.
- **`omnia-infer bench`**: measures any OpenAI-compatible chat endpoint (this gateway or
  another) with streamed requests from `--concurrency` clients in a closed loop: TTFT (to the
  first token of text), TPOT ((end - first token) / (tokens - 1)), inter-token latency,
  end-to-end latency (p50, p90, p99, mean), output tokens and requests per second of wall time
  (the first measured send to the last end), and, given `--slo-ttft-ms` and/or
  `--slo-tpot-ms`, goodput (requests meeting every bound per second).
  - Flags: `--url` (`http://127.0.0.1:8721`), `--model` (required), `--mode cpu|gpu`,
    `--concurrency` (4), `--requests N` (32) or `--duration SECONDS`, `--warmup` (1, not
    measured), `--prompt TEXT` or `--prompt-file PATH`, `--max-tokens` (128), `--ignore-eos`,
    `--timeout` (600 s per request), `--slo-ttft-ms`, `--slo-tpot-ms`, `--per-request`,
    `--quiet`.
  - The key comes from `OMNIA_INFER_API_KEY` only, never a flag (a shared machine's process
    list shows flags), and is never printed.
  - JSON lines on stdout, keys sorted: `bench_start` (the plan and the version), `request`
    (with `--per-request`), `summary`, and `error`; a table on stderr unless `--quiet`.
  - Each request sends `X-Request-Id: bench-<run>-<n>`, so it joins the gateway's access lines.
  - Exit codes: 0; 1 `bench_failed` when no request succeeded; 2 a usage mistake; 130 Ctrl+C,
    after the summary of what was measured.
  - Standard library only. CI runs it end to end against a fake streaming engine, and under a
    fixed clock with one client its summary is the same to the byte.
- A guide: [watching and measuring it](docs/guidance/monitoring.md).

### Changed

- The gateway's own log lines (a model starting or stopping, a load waiting for room, a stop
  that failed) go through Python's `logging` to stderr, as uvicorn's already did, instead of
  `print()` to stdout.
- One access line per request, written by the gateway with the request id, route, status, model
  and mode, durations, outcome and client, replaces uvicorn's access log. An answered request to
  `/health` or `/metrics` is logged at DEBUG, below the INFO the server logs at, so it writes no
  line (Omnia polls `/health`); a refused one (401, 403, 429) is logged at INFO like any other.

### Not in this release

- **vLLM's per-request OTLP spans to a local JSON-lines collector** move to the node agent
  (0.11). vLLM's exporter speaks only OTLP protobuf (HTTP or gRPC), so a standard-library
  collector would mean decoding protobuf by hand for one Linux-only engine, and it needs a
  listener: a new loopback port, or a token-guarded gateway route the engine would have to
  authenticate to. The agent is where engine metrics and spans are to be normalised. This
  release ships the join key: the request id reaches vLLM as its own.

## 0.8.4 (2026-12-09)

### Fixed

- **A model on the managed llama.cpp build starts.** With no operator binary, the gateway looked
  for `llama-server` in `<home>/engines/llamacpp/env/bin/` (a venv's layout), where the install
  never puts it, so the model failed to start with a `FileNotFoundError`. The launch now runs the
  binary where the install unpacked it, read from the same pin. Nothing to reinstall: an env
  prepared before is found where it already is.
- **The Windows llama.cpp builds install.** Each pinned archive now names where its own
  `llama-server` sits: the macOS and Linux tarballs keep it in `llama-b12977/`, the Windows zips
  (CPU, Vulkan, CUDA) at their root as `llama-server.exe`. Before, every archive was read as the
  tarballs' layout, so preparing llama.cpp on Windows stopped with `engine_unusable`.

### Added

- `serve` logs one warning at start for a `[context."<id>"]` table whose id a hand `[[models]]`
  entry also serves: the hand entry takes the catalog model's place, so the table has no effect.

## 0.8.3 (2026-12-08)

### Added

- **Each text model's context, set by the operator.** A `[context."<model id>"]` table in the
  server's `config.toml` sets a catalog text model's `ctx_size` (tokens for the whole server
  process), `parallel` (requests at once, each in its own slot: one request holds
  `ctx_size / parallel`, unless the model runs a unified cache) and `kv_cache_type` (`f16`, the
  default, `q8_0` or `q4_0`). `OMNIA_INFER_CTX_SIZE` sets `ctx_size` for every text model whose
  table does not. llama.cpp gets them as `-c`, `-np` and `-ctk`/`-ctv`; vLLM as
  `--max-model-len`, `--max-num-seqs` and `--kv-cache-dtype fp8` (`q4_0` has no vLLM equivalent
  and is refused). `serve` checks them at start and stops with a `config` error naming the
  mistake: an unknown key, a value of the wrong type, `parallel` below 1, a table for a model id
  the catalog does not have or for a model that is not a text model, or a window per request
  beyond what an installed model was trained on (its GGUF's `<arch>.context_length`, or the
  catalog's record for a vLLM model). A request that meets such a setting later (the file edited
  while serving) is answered `not_configured`.
- **Placement counts the KV cache of the configured window.** The memory a text model asks of a
  GPU is the catalog's figure, less the KV cache of the catalog's own window, plus the cache of
  the configured one, so a long window is never seated where it cannot fit, and the same window
  in `q8_0` is seated where it does. The cache is computed from the GGUF's own header, read once
  with a small reader of the standard library (no new dependency): its layers, KV heads (one
  count or one per layer), key and value widths, and sliding window, a sliding layer holding only
  its window and one micro-batch per slot. Where the header cannot be read (a vLLM model, an
  `hf_repo` model), the catalog's figure is kept.
- `GET /v1/models` reports the configured window in `context_tokens`; `GET /admin/models` adds
  each mode's `ctx_size`, `parallel` and `kv_cache_type`.

### Changed

- A llama.cpp model with parallel slots is sent that many requests at once (Gemma 4 26B: two);
  before, the gateway sent one at a time whatever `-np` said. Gemma's `-np 2` is now the
  catalog's `parallel = 2` rather than one of its server arguments.

## 0.8.2 (2026-12-08)

### Added

- **Each model says its context window.** `GET /v1/models[/{id}]` adds `context_tokens`, the
  tokens one request may hold, prompt and output together, and `max_output_tokens`, 0 for no cap
  beyond that window (no engine caps it today), so a client can size `max_tokens` from the model.
  A text model's is what its engine is launched with: llama.cpp's `ctx_size` shared out over its
  parallel slots (8192 for the Qwen models and for each of Gemma's two slots), vLLM's
  `max_model_len`, and a hand `[[models]]` entry's own option; the largest of its usable modes.
  Speech, voice, image and embedding models, and MLX models, report 0, as does any server older
  than 0.8.2 (the client decodes a missing field as 0). Informational only: a request whose
  `max_tokens` and prompt exceed it is still passed to the engine, which refuses what does not
  fit as before.
- `GET /admin/models`: each mode's `ModelModeState` adds `context_tokens`, the same per mode.

## 0.8.1 (2026-12-08)

### Fixed

- **A gateway that died without cleaning up no longer locks its home for good.** The home lock
  (`state/gateway.lock`) is now an OS lock held for the gateway's whole life (`flock` on macOS
  and Linux, `msvcrt.locking` on Windows), which the OS drops when the process ends however it
  ends. A home is in use only while a live process holds that lock: a lock file left behind is
  stale whatever pid it names, so a pid the OS has since reused for an unrelated process no
  longer makes `init`, `serve` and `models prepare|fetch|remove` refuse with `home_in_use`. A
  stale lock is replaced silently, with an INFO log. On release the file is emptied, not
  removed.

## 0.8.0 (2026-12-08)

Installed models, no selection: every model whose weights are installed for a mode, with its
engine prepared for that mode, answers a request that names it. It loads on the first request,
unloads when idle or when another load needs the room, and many models share a GPU while their
memory fits.

### Breaking changes

- **The selection is gone.** `GET`/`PUT /admin/selection`, the `Selection`, `SelectionUpdate` and
  `ModelChoice` schemas, `ApiPaths.ADMIN_SELECTION`, `AdminClient.selection()`/
  `update_selection()` and the `omnia-infer selection` command are removed, with no alias. A
  `[selection]` table left in `config.toml` is no longer read.
- **`model_not_served` is now `model_not_installed`** (404): a known model whose weights are not
  installed in the mode asked for (or in any mode it runs in here, when none was asked for).
- **The mode travels in the `X-Omnia-Mode` request header** (`cpu` or `gpu`; the constant is
  `omnia_infer.client.schemas.values.MODE_HEADER`). A request's `model` stays the bare id. Without
  the header the server takes the mode the model is loaded in now, else GPU where it is installed
  and the GPU can run it, else CPU. A mode it is not installed in answers 404
  `model_not_installed`, with no fallback; any value but `cpu`/`gpu` is a 400. The header never
  reaches an engine.
- **`GET /v1/models`** lists every installed model once, with `modes` (what a request may name it
  in) and `loaded_modes` (what runs now); `mode` and `on_gpu` are gone.
- **`GET /admin/models`**: `ModelModeState.served` and `disk_mib` are gone (see Added for what
  replaces them).
- **`[devices] single_device` is gone**: `[devices] max_gpus` replaces it, and `max_gpus = 1`
  (the default) is what `single_device = true` did.
- `Job.kind` is `prepare`, `fetch` or `remove`; `ServerStatus.api` is `"0.8"`.

### Added

- **`POST /admin/models/{id}/fetch`** (admin): `{"mode": "cpu"|"gpu"}` downloads a model's
  weights for that mode, as a `202` `Job` of kind `fetch`. Refused at once with `404 not_found`,
  `400 model_not_offered`, `400 mode_unsupported`, or `409 model_not_prepared` when its engine's
  env is not prepared for the mode. `AdminClient.fetch_model(model_id, mode)`.
- **`GET /admin/models` with any token.** A token without the `admin` scope sees each model's
  installed and supported modes only (and no model left with none); `can_manage` says whether
  the token may download, prepare and remove. Each mode now says `supported` (offered, an engine
  runs it here, and its env is prepared), `installed` (its weights are on disk), `loaded`, and,
  while loaded, `device` (`nvidia:0`, `cpu:0`) and `offload`. Each model says `installed_mib`,
  what its weights folder really holds: what removing it frees.
- **`DELETE /admin/models/{id}?part=weights`** stops the model in every mode it runs in, and the
  job reports `freed_mib`.
- **`/v1` errors:** `409 model_not_prepared` (installed, but its engine's env is not prepared),
  `400 model_not_offered`, `400 unknown_model`, and `503 model_not_ready` with `Retry-After` once
  a request has waited `[queue] load_wait_seconds` (300 by default) for its model to load; the
  load goes on.
- **GPU scheduling.** Models are packed onto at most `max_gpus` GPUs (`OMNIA_INFER_MAX_GPUS`, or
  `[devices] max_gpus`; 1 by default). A model needing M MiB goes onto a GPU already held, the
  one it leaves fullest; else a new free GPU while fewer than `max_gpus` are held (`[devices]
  exclusive` still keeps it off a GPU another user computes on); else the least recently used
  idle models there are unloaded; else, for an engine that can (llama.cpp's GPU layers, vLLM's
  `--cpu-offload-gb`; not diffusers, whose offload is all-or-nothing), part of its weights stays in system RAM — at most
  `max_offload` of them (`OMNIA_INFER_MAX_OFFLOAD`, or `[devices] max_offload`; 0.25 by default)
  and only while the RAM has room; else it waits. A waiting load drains the least recently used
  models whose going makes room: their requests in flight finish, new requests for them wait,
  then they are unloaded and the load goes ahead; the requests that waited then load their own
  model again like any other. Waiting loads go first come, first served, so a steady stream of
  requests to one model never starves another's load; nothing in flight is ever interrupted. A
  model never spans GPUs. `GET /admin/status` and `GET /admin/models` show each loaded model's
  device and offload share.
- `InferClient(mode="gpu")` sends the mode header with every request.
- The Qwen3 GGUF models carry their layer counts, so llama.cpp can keep a share of their layers
  in system RAM.

### Fixed

- A full waiting room answers `503 queue_full` with `Retry-After` instead of a bare 500.
- A streamed reply counts as a request in flight until its last chunk: it keeps its model from
  being unloaded, by the idle timeout or to make room.
- Requests arriving while a model loads wait for that one load instead of placing it again.

### Upgrading

Stop the server, upgrade, and start it: no migration is needed. The models a 0.7 server served
are still installed (their weights are on disk) and answer as soon as a request names them. A
`[devices] single_device = true` line should become `max_gpus = 1`; the `[selection]` table may
be deleted. A client sends the mode it wants in `X-Omnia-Mode` rather than relying on the
selection's.

## 0.7.6 (2026-12-08)

### Fixed

- Weights are present when every pinned file is in the models folder at its pinned size, checked on
  disk (a stat, no hashing), so moving the folder (`--models-dir`) keeps them; the record follows the
  disk. Partial `.part` files never count. A restart refreshes each selected model's record the same
  way, so a model whose weights moved with the folder is served instead of answering "still being
  prepared".
- A pick (and `fetch`) always runs its weights step: files already there are verified by sha256 once
  and nothing is downloaded; a file at the right size but the wrong content is fetched again. The
  disk-space check before a fetch counts only the files not already there.

## 0.7.5 (2026-12-08)

### Changed

- **A model's environment is its engine's.** "Prepared" is no longer recorded per model: a
  model's `env` in a mode (`GET /admin/models`) comes from its resolved engine's install for
  that mode alone, so preparing one Whisper size prepares every size on faster_whisper, and
  `?prepared=true` lists them all. A matching lock is `prepared`, another lock is
  `update_available`, an adopted operator binary is `prepared`, and anything else is
  `not_prepared`. `PUT /admin/selection` refuses `409 model_not_prepared` by the same rule (an
  `update_available` engine still serves a pick).
- `DELETE /admin/models/{id}?part=env` (and `part=all`) removes the ENGINE's env for the mode,
  so every model on that engine becomes not prepared there, and each one served in that mode
  stops. Removing a model's weights (`part=weights` or `all`) stops it whatever mode it is
  served in. The env folder, shared by an engine's modes, is deleted once no mode is left and no
  hand-config model still runs on it.
- `state/library.json` keeps weights only: `prepared_modes` and `engines` are no longer
  written, and are ignored when an older file still has them.

### Added

- **Where the weights live**: `serve --models-dir <dir>`, `OMNIA_INFER_MODELS_DIR`, or
  `[paths] models = "<dir>"` in `config.toml` (relative to the home), in that order of
  precedence, instead of `<home>/models` (`--models-dir` also on `models` and `selection`, so
  the CLI and the gateway look in the same folder). Every fetch, every worker's weights path
  and every engine cache (`HF_HUB_CACHE` of a catalog pick, `LLAMA_CACHE`) follow it; engine
  envs and state stay under the home. `state/library.json` records the folder weights were
  fetched into: weights fetched under another folder count as absent and are fetched again on
  a pick, rather than a worker starting on an empty folder.

## 0.7.4 (2026-12-08)

- The sentence-embedding model is listed as "MiniLM".

## 0.7.3 (2026-12-08)

### Added

- **Model families**: every catalog model, and every `LibraryModel` in `GET /admin/models`,
  carries `family` and `size_label`. Models that differ only by size share a family, so a client
  can show them as one entry with a size picker: "Qwen3 Instruct" (`1.7B`, `4B`) and "Whisper"
  (`tiny` ... `large-v3-turbo`). Piper voices are the "Piper" family, labelled by voice. A model
  alone in its family ("Gemma 4", "Qwen2.5 Instruct", "Kokoro", "VietTTS", "MiniLM",
  "SDXL Turbo") has `size_label` "". Both fields default to "" in the client, so it still
  decodes an older server's listing.

### Changed

- The MiniLM model is named "Sentence embedding (MiniLM)" (was "Sentence vectors (MiniLM)");
  its id `all-minilm-l6-v2` is unchanged.

## 0.7.2 (2026-12-07)

### Fixed

- **A model never starts on a GPU another OS user computes on** (`[devices] exclusive`, on by
  default). Placement used to choose any GPU with enough free memory, so on a shared server a
  vLLM or SDXL model could land on a card holding other users' processes. Now a model that
  computes on a GPU starts only where every compute process belongs to the server's own OS user
  (or there are none): NVIDIA's `nvidia-smi --query-compute-apps` and ROCm's
  `rocm-smi --showpids` list the pids, each owner is read (`/proc` on Linux, the process token on
  Windows), and a pid whose owner cannot be read counts as another user's. This is checked at
  every start, never only at startup; a model already running keeps its GPU when another user
  arrives on it, and a running replica is no longer re-placed on every request. With no eligible
  GPU, a request is answered 503 `gpu_unavailable` (`reason_code`: `in_use_by_another_user`):
  there is no fallback to a shared card, and no other process is touched. With
  `[devices] single_device`, a held GPU that becomes shared refuses the same way. Apple Silicon
  and Vulkan devices cannot show their processes' owners and are placed as before.
  `[devices] exclusive = false` restores 0.7.1's placement.
- **vLLM's free-memory margin is configurable**: `[engines.vllm] memory_margin_gib` (default
  2.0, was a fixed 768 MiB), or a model's own `memory_margin_gib` option. `[engines.<engine>]`
  is read as defaults for that engine's options whenever a model's pool is built.
- **Running out of GPU memory while an engine starts is `insufficient_memory`**: a worker that
  exits during startup or warm-up saying `CUDA out of memory`, `OutOfMemoryError`, or vLLM's own
  "less than desired GPU memory utilization" / "No available memory for the cache blocks" is
  answered 503 `gpu_unavailable` (`reason_code`: `insufficient_memory`), not a generic engine
  failure.

### Added

- `GET /admin/machine` reports, per GPU, `eligible` and `eligibility` (why: "no processes",
  "only this server's own processes", "in use by another user", ...), naming no other user.
  `omnia-infer devices` prints the same reason per device, under the home's own
  `[devices] exclusive` (the command now takes `--home`, as every other command does).

## 0.7.1 (2026-12-07)

### Fixed

- **An unknown `model` on a `/v1/*` request answers 404 `model_not_served`, not a bare 500.**
  `InferenceService.call()` routed a request's `model` through `ModelManager.route()` without
  catching its `ModelNotServed` (a plain `LookupError`, not an `InferFailure`), so it escaped
  every exception handler uncaught. `POST /v1/audio/speech` is where it was first seen, but the
  same uncaught leak reached every route that resolves a model: `/v1/chat/completions`,
  `/v1/completions`, `/v1/embeddings`, `/v1/audio/transcriptions` and
  `/v1/images/generations` too. It is now caught once, in `InferenceService.call()`, and raised
  as `ModelNotServedFailure` — the one error model's `model_not_served` (404) every route
  already shares for its other refusals.

## 0.7.0 (2026-12-07)

The package is reorganised into five layers (`core/`, `devices/`, `inference/`, `server/`,
`workers/`, plus the root `cli.py`): 179 `.py` files in 41 packages, down from 260 in 54. The
rules it keeps — naming, package and module size, small-module merging, layering, and what a
worker may import — are now checked by `tests/architecture/`. See CONTRIBUTING.md
("Code layout").

### Breaking changes

- **0.5's routes are gone.** `GET /capabilities`, `GET`/`PUT /setup`, `DELETE /setup/job`,
  `GET /status`, `GET`/`PUT /settings`, `POST /warm` and `POST /stop` are removed; use
  `/admin/*` (`docs/openapi.json`). A removed path fails closed: 403 for a use token, 404 for an
  admin token. The client drops its `ApiPaths.LEGACY_*` constants.
- **The 0.3–0.5 home upgrade is gone.** `OMNIA_LLM_HOME` and `~/.omnia-llm` are no longer read;
  0.5's `state/api-key.txt` is no longer adopted as a token (a token already in `tokens.json`
  keeps working); an old `[managed]` config is no longer converted, and `init` no longer
  migrates anything. The config tables only that upgrade read (`[server]`, `[paths]`,
  `[devices]` as a section reader, `[managed]`) are gone; a hand-written `[[models]]` table is
  still served.
- **An install record entry always means the engine's own environment.** The `env="gateway"`
  adoption (an engine 0.5 had installed beside the gateway) is no longer read: prepare such a
  model again. A hand `[[models]]` engine with no install record and no environment of its own
  still runs on the gateway's interpreter.
- **`GET /health` says the server's version**: `{"status": "ok", "version": "0.7.0"}` (was
  `{"ok": true}`), still with no token. The client gains `Health` and `InferClient.health()`.
- **Worker module paths** are now packages: `python -m omnia_infer.workers.stt` (`.tts`,
  `.embeddings`, `.image`), each with a `__main__.py`. An engine environment prepared by 0.6.x
  is re-pointed at the 0.7.0 worker package when `serve` starts, so an already prepared model
  still starts.
- **The client now ships inside `omnia_infer`** as `omnia_infer.client` (no separate
  `omnia-infer-client` distribution): install one package; a consumer vendors
  `omnia_infer/__init__.py` plus `omnia_infer/client/`, and imports
  `from omnia_infer.client import InferClient, AdminClient`. Three modules are renamed:
  `client.py` is `inference.py`, `admin_client.py` is `admin.py`, `schemas/common.py` is
  `schemas/values.py`.
- **`python -m omnia_infer.cli` is dropped**; `omnia-infer` and `python -m omnia_infer` stay.
- **Module paths moved** for anything importing the package directly (the gateway's own
  modules are not a public API): for example `omnia_infer.api` is `omnia_infer.server.api`,
  `omnia_infer.engines` is `omnia_infer.inference.engines`, and the engine locks live in
  `inference/engines/locks/` inside the package.
- **Removed names:** `WorkerPoolBuilder`, `ConfigSource`, `JsonLines`, `LlamaServerCheck`,
  `LocalLlamaServer`, `LegacyKey`, `AppConfig`, `ServerConfig`, `PathsConfig`, `DevicesConfig`,
  `ManagedConfig`, the config `ModelChoice`, `HomeMigrationV05`, `LegacyHome`, the `V05*`
  classes, `workers.titled` and `LEGACY_IDS`; the never-created `migrate` job kind.

### Fixed

- **A cancelled prepare ends `cancelled`, not `failed`.** Cancelling a prepare job mid-install
  ended it `failed` with `engine_error`; it now ends `cancelled` with no error code, and the
  half-built environment is removed. A cancel also reaches a llama.cpp or CUDA download, and
  stops the plan before its next step.
- **The runtime size is right.** The llama.cpp archives and the CUDA wheel were pinned in bytes
  but read as MiB, so a Mac's llama.cpp runtime showed as about 17,066 GB (`env_mib=17066377`).
  Both now carry their exact byte size (which the download is verified against) and show it in
  whole MiB: 18 MiB for that archive. The CUDA runtime download, which would have failed its
  size check, now passes it.
- **Prepare and download progress moves.** A prepare job's bar jumped from 0% to 100% (the
  first step finishing filled it), and a model with several files did the same. One bar now
  covers the whole plan, or all the files, each part weighted by its size; pip's install
  advances it package by package. It never goes back.
- **Kokoro and Piper speak from a deep home.** espeak-ng truncates its data path at 159
  characters, so Kokoro failed every request with a 500 when the home was deep (a macOS home
  inside Omnia's add-on folder runs to about 185). Both now hand espeak-ng a copy of its data
  under a short per-user temp folder.
- **The test suite passes on Windows.** Tests expect the platform's interpreter path
  (`Scripts\python.exe`), and the tar-symlink test is skipped there.
- **vLLM no longer asks for more GPU memory than its device has free.** The catalog's
  `gpu_memory_utilization=0.9` asked a 24 GB card for ~21 GiB even when only ~14.6 GiB was
  free on a shared card, so vLLM refused to start. Each launch now asks for
  `min(configured, (free - 768 MiB) / total)` on the device the placement probe chose, and a
  device without the model's own need free (less that margin) is refused before vLLM starts:
  `gpu_unavailable`, `reason_code` `insufficient_memory`.
- **A model whose device is taken answers `engine_busy`, not a 500.** When no device has the
  room (another model or user holds it, or the model in the way kept serving past the drain
  timeout), every `/v1/*` call now answers 503 with the new code `engine_busy` and a
  `Retry-After` header; the client knows the code (`ErrorCode.ENGINE_BUSY`), and
  `docs/openapi.json` documents the retryable 503 on every route that reaches a model.

## 0.6.4 (2026-12-07)

- A picked vLLM model never started: its worker was launched through the env's `vllm` console
  script, whose shebang pip writes with the staging venv's path, gone once the env is renamed
  into place (`FileNotFoundError: …/env/bin/vllm`). vLLM now runs as
  `<env python> -m vllm.entrypoints.cli.main serve …`, like every other Python engine.

## 0.6.3 (2026-12-07)

Preparing vLLM or diffusers (CUDA), or kokoro, on a real Linux CUDA server failed with "pip
exited with code 1" -- pip, run by hand against the checked-in lock, said why: `ERROR: Could
not find a version that satisfies the requirement torch==2.9.1+cu126 … No matching distribution
found`.

- **Every lock resolved against an extra index now records that index in the lock file
  itself.** `scripts/lock_engines.py` compiled diffusers' and vLLM's CUDA locks, and kokoro's
  CPU/CUDA locks, with `--extra-index-url` (PyTorch's own wheel index, for a `+cu126`/`+cpu`
  local version PyPI alone does not have) but never recorded it (`--emit-index-url`), so the
  installer's pip, reading only the lock file, only ever saw PyPI. The 7 affected locks now
  carry `--index-url`/`--extra-index-url` lines; their pins and hashes are unchanged.
- **No lock's header carries one machine's absolute path any more** (a public repo's own
  concern): `scripts/lock_engines.py` now passes `--custom-compile-command`, so a lock names its
  own reproduction command (`python scripts/lock_engines.py <engine>`) instead of uv's full
  invocation. All 22 checked-in locks had this fixed in place (header only; no re-resolve).
- **A failed install says why, not just an exit code.** `SubprocessPipRunner` keeps pip's last
  ~20 non-empty output lines; `EnvBuildError` (and the job's own failure message) now shows
  them, instead of only `pip exited with code 1`.

## 0.6.2 (2026-12-07)

- Preparing an engine that needs the standalone CPython 3.12 (vLLM, diffusers) failed on a
  gateway running Python 3.10.12 or 3.11.4 with "would link to …, which is outside the
  destination". Those interpreters' backported `data` tar filter resolves a relative symlink
  against the archive root instead of the link's folder (CPython gh-107845), so it refused
  python-build-standalone's valid `share/terminfo` links. On those interpreters the archive is now
  unpacked with the `tar` filter after omnia-infer's own checks, which already keep every member
  and every link target inside the destination; fixed interpreters keep the `data` filter.

## 0.6.1 (2026-12-07)

0.6.0's first real deployment, on a Linux GPU server, found that every `/v1/*` call and every
pip-based engine install were broken — no test drove a real HTTP request through the gateway
proxy to a real worker process, or called `EnvBuilder`/`PipRunner` with their real callback.

- **Every `/v1/*` call is reachable again.** `Worker.send()` no longer replays the inbound
  request's hop-by-hop headers (RFC 7230 §6.1) nor its `Host`/`Content-Length` onto the local
  worker: a rewritten (so differently sized) body used to reach a real worker under a stale,
  mismatched `Content-Length`, crashing a vLLM/uvicorn worker with "Too much data for declared
  Content-Length".
- **Transcription works again.** The speech worker's own `Content-Type` lookup is
  case-insensitive now — the gateway forwards headers lowercase (ASGI-style), so the worker's
  capitalised lookup always missed, refusing every transcription as "expected
  multipart/form-data".
- **Every pip-based engine install reports progress again, instead of crashing before a
  package is downloaded.** `EnvBuilder`/`PipRunner`'s own progress callback now takes
  `(done, total)`, the one shape every install step already reports through, instead of a
  single percent no real caller ever passed.
- **vLLM, diffusers, faster-whisper, piper, sentence-onnx and mlx each declare the Python
  their checked-in lock was resolved for** (vLLM and kokoro at 3.12; the rest at 3.13), and the
  gateway now provisions a matching standalone CPython per minor version it needs (one pin was
  not enough: the single 3.12.16 build used to be handed to every engine regardless of what its
  own lock actually needed). A gateway whose own interpreter and every pin alike miss a
  requirement now fails loudly with `NoPythonAvailable` naming why, instead of handing a
  mismatched interpreter to pip, which exited 1 on packages resolved for another version.
- **A model served in GPU mode reports it.** `GET /v1/models` answered `"mode": ""` and
  `"on_gpu": false` for a model restored or picked in GPU mode (`ModelManager.listing()` never
  surfaced either); both now reflect the model's real mode.

## 0.6.0 (2026-12-07)

The server's admin routes move under one `/admin` prefix, each now a typed resource instead of
a handful of ad hoc endpoints: `/status` → `GET /admin/status`; `/capabilities` → `GET
/admin/machine` (this machine), `GET /admin/engines` (what each engine can run), `GET
/admin/models` (the catalog, prepared or not); `/setup` and `/setup/job` → `GET`/`PUT
/admin/selection` and `GET /admin/jobs[/{id}]`; `/settings`, `/warm` and `/stop` keep their
names, under `/admin/`. `/health` and every `/v1/...` route are unchanged. A token's scope
(`admin` or not) is checked the same way as before; an existing token keeps working.

What a `/v1` request sees (model ids, modes, errors) is unchanged by this release; what runs a
model underneath — which engine, which build — is an internal detail this release does not
change the shape of, only where its own code lives.

- **A server still reachable from a 0.3-0.5 Omnia.** `/capabilities`, `GET`/`PUT /setup`,
  `DELETE /setup/job`, `/status`, `/settings` and `/stop` keep answering, translated onto the
  new services underneath, so an Omnia still pinned to an older release keeps working against a
  re-initialised 0.6 server (one release; both sides move to the new paths together, §6).
- **An existing 0.3/0.4/0.5 home migrates on its own.** The first `serve` or `init` of an
  existing home carries its selection, its llama.cpp build and a faster-whisper install beside
  the gateway's own interpreter forward, with nothing re-downloaded; the old `config.toml` is
  kept as `config.toml.v05.bak`.
- **`omnia-infer init`/`models`/`engines`/`selection`** join `serve`/`token`/`devices`: an
  operator prepares, fetches, removes and chooses models from the command line, over the same
  services `/admin/*` uses — no running server or token needed.

**Still ahead before this is a finished release:** a 0.3/0.4/0.5 home's own text model weights
(0.6's llama.cpp integration resolves them through a different cache format) still re-fetch
once rather than being found in place; `omnia-infer openapi` (dumping `docs/openapi.json`).

## 0.5.1

Found in Omnia's speech recognition test: a learner picked whisper-small.en, which the server
did not serve, and the transcript came back from whisper-large-v3-turbo, the speech model it did
serve. Nothing said the model had been swapped.

- **A model this server does not serve is refused, never answered by another.** A `/v1` request
  whose `model` names no model of its kind served here (speech, text or image alike) is a `404`
  with `type` `model_not_served`, naming the models of that kind it serves and how an admin sets
  the asked one up. Nothing starts. Until now it went to the first model of the kind, so a client
  that showed the reply as the model it asked for showed the wrong one. A request that names no
  model is still answered by the first model of its kind, and one for a kind with no model set up
  is still `501` (`not_configured`).

**Moving to 0.5.1.** A client that sent a name the server does not serve (OpenAI's `whisper-1`,
a shorter name such as `sdxl` for `sdxl-turbo`, or `omnia-local`, the id used before the shipped
ids were renamed after their models) now gets the `404`: send an id from `GET /v1/models`, or no
`model` at all.

## 0.5.0

Each model now has its own mode. On a GPU server the maintainer wanted the large text model on the
GPU and speech recognition on the processor at the same time; 0.4 had one mode for the whole
server, so both went to the GPU or both to the processor. Omnia's endpoint card puts a CPU | GPU
choice on each model row from this release on.

- **A mode per model.** `PUT /setup` takes `{"text": {"model", "mode"}, "stt": [{"model",
  "mode"}]}`. 0.4's form (`mode` and plain ids) is still taken, and the two mix: `mode` alone
  moves every model to it, an id alone keeps the mode its kind had. A mode that cannot run here
  is refused naming the kind of model it was chosen for (`the stt model's gpu mode cannot run
  here: ...`), with the same codes as before; the other models' modes stay possible. Only what
  the chosen models need is fetched: the llama.cpp build of the text model's mode (the CPU and
  GPU builds may both be installed), cuBLAS when a speech model runs in GPU mode on CUDA.
- **Text on the GPU and speech on the processor, side by side.** A model may name its own device
  probe (`probe = "cpu"` in its `[[models]]` entry); a managed home writes it for a model in CPU
  mode beside models on the GPU. On a shared server whose models take turns on one GPU, a model
  on the processor is no longer in that queue: it is never stopped to make room on the GPU, nor
  waits for it.
- **What is on the GPU is reported, stopped and timed out apart.** `/capabilities` and
  `GET /setup` keep 0.4's `selection.mode/text/stt` and add `selection.choices` (each model with
  its `mode`, where it `runs_on`, and whether it is `viable` there) and `selection.on_gpu`.
  `POST /stop {"device": "gpu"}` stops only the models on a GPU; `PUT /settings` takes
  `"device": "gpu"|"cpu"` for an idle timeout of that device's alone; `/status` adds each model's
  `on_gpu` and a `gpu` summary. Without `device`, both act on every model, as in 0.4.
- **Room for long prompts.** Each pinned text model carries its own context size: 8192 tokens
  for the Qwen models (one request may use it whole) and 16384 for Gemma (two parallel requests
  of 8192). 0.4 wrote 4096 for all of them, which Gemma's two slots split into 2048, and Omnia's
  assistant (about 3,000 tokens a prompt) was refused. `needs_mib` now counts the KV cache of that
  context (Qwen3 1.7B: 2300 MiB, measured at about 2.0 GB on an M4; Qwen3 4B: 3900 MiB), so a
  small machine is told sooner that a model does not fit. A `ctx_size` raised by hand in
  `config.toml` is kept by later `init` runs and setup changes.
- **A prompt longer than the context says so.** llama.cpp's `400 exceed_context_size_error` ("try
  increasing it") reaches the client with the prompt's length, the model's context and what to
  change, under the same `type`, with `n_prompt_tokens` and `n_ctx`.
- `omnia-infer init` takes `--text ID:MODE` and `--stt ID:MODE`; its JSON line adds `choices`.

**Moving to 0.5.** Nothing to do by hand. A 0.4 home's `[managed]` table (one `mode`, `text`,
`stt`) is read as its models, each in that mode, and written in the new shape
(`[managed.selection]`) by the next `init` or setup change; 0.4's clients keep working. A 0.5 home
cannot be read by 0.4: going back needs 0.4's `init --mode <mode> --port <port>` to write the
home again (its tokens and downloads stay).

## 0.4.2

Found on a Windows PC with an NVIDIA GPU: during `PUT /setup`, the job's `percent` went back at
every step change (10% to 6% and back), reached 36%, then jumped to 100% when the job finished.

- **The setup percent only goes up.** When a job moved to its next step (the llama.cpp build,
  the CUDA libraries, a model), the bytes of the step's last file were dropped from the count.
  They are now counted as finished at every step change as well as between files, so `percent`
  in `GET /setup` grows with the download and stays at 99 until the job is `done`.
- **No "CPU load unknown" at every model start on Windows.** Windows has no load average, so
  the CPU load cannot be read there; models still start as on an idle CPU. That is now logged
  once, at debug level, instead of ending every model's start line.
- **The code is laid out by responsibility.** The move itself changes no behaviour: the
  commands, their flags, JSON lines and exit codes, the HTTP API, config keys and environment
  variables are as in 0.4.1. The command line is one class per subcommand, the gateway's routes one router per area,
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
