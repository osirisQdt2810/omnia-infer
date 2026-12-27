"""The TTS synthesizers, each behind the one worker front in ``app.py``; ``speak`` returns raw
16-bit PCM samples for :class:`~omnia_infer.engines.tts.worker.encoder.AudioEncoder` to wrap.

    RequestError    a request a synthesizer refuses (one for all three)
    KokoroWorker    Kokoro-82M, 54 English voices (moved from Omnia's ``kokoro_server.py``);
                    its pin tables are ``pins.py``
    PiperWorker     piper-tts, CPU, one voice per model (its ``.onnx`` + ``.onnx.json`` pair)
    VietTtsWorker   open Vietnamese TTS (``dangvansam/viet-tts``, installed from GitHub)
    EspeakDataPath  a short path to espeak-ng's data, for the two that phonemize with it

Kokoro's files are fetched by the gateway's own ``install/fetch`` before this worker is ever
started; ``PinnedFiles.verify`` only checks what the fetch already put on disk.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional

from omnia_infer.engines.tts.worker.pins import (
    CHECKPOINT_FILE,
    CONFIG_FILE,
    MODEL_FILES,
    REPO_ID,
    VOICE_FILES,
)


class RequestError(ValueError):
    """A request a synthesizer refuses (unknown voice, nothing to speak, unreadable voice)."""


def resolve_device(requested: str, *, cuda: bool, mps: bool) -> str:
    """``auto`` is CUDA when there is one, else the CPU (MPS measured slower, Omnia's own
    measurement: skipped unless explicitly asked for — needs reconfirming on current torch/MPS,
    §7)."""
    available = {"cpu": True, "cuda": cuda, "mps": mps}
    if requested in available:
        return requested if available[requested] else "cpu"
    return "cuda" if cuda else "cpu"


class EspeakDataPath:
    """espeak-ng keeps its data folder's path in a fixed buffer and truncates a longer one (at
    159 characters on macOS), then fails to find ``phontab``: an engine env inside a real home
    (Omnia's add-on folder on a Mac runs to about 185) is past that. ``short()`` hands espeak a
    copy of the folder (about 20 MB) under a short, per-user, stable root instead. A copy, not a
    link: phonemizer resolves the path it is given, which would undo a link."""

    #: The longest data path handed to espeak-ng: its buffer, less room for the file names it
    #: appends.
    MAX_CHARS = 150

    def __init__(self, root: Optional[Path] = None) -> None:
        # Windows' temp folder is already the user's own; a POSIX /tmp is shared.
        owner = f"-{os.getuid()}" if hasattr(os, "getuid") else ""
        self.root = root or Path(tempfile.gettempdir()) / f"omnia-espeak{owner}"

    def short(self, data_dir: Path) -> Path:
        """``data_dir`` itself when it is short enough, else its copy under the root — or
        ``data_dir`` when the root cannot be used safely (a link, or someone else's folder)."""
        data_dir = Path(data_dir).resolve()
        if len(str(data_dir)) < self.MAX_CHARS:
            return data_dir
        copy = staging = None
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not self._owned():
                return data_dir
            # Keyed by the folder's path and when it was made: a rebuilt env gets a fresh copy.
            key = f"{data_dir}|{data_dir.stat().st_mtime_ns}"
            copy = self.root.resolve() / hashlib.sha256(key.encode()).hexdigest()[:12]
            if not copy.is_dir():
                staging = copy.with_name(f"{copy.name}.{os.getpid()}")
                shutil.rmtree(staging, ignore_errors=True)
                shutil.copytree(data_dir, staging)
                os.replace(staging, copy)
        except OSError:  # another worker finished the same copy first, or the disk refused
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            return copy if copy is not None and copy.is_dir() else data_dir
        return copy

    def _owned(self) -> bool:
        """The root is this user's own folder, not a link or someone else's: what is in it is
        then what this class put there."""
        if self.root.is_symlink():
            return False
        return not hasattr(os, "getuid") or self.root.lstat().st_uid == os.getuid()


class KokoroWorker:
    """One Kokoro model, loaded once; ``speak`` returns raw 16-bit PCM samples."""

    #: The rate Kokoro speaks at.
    sample_rate = 24000

    def __init__(self, model_dir: str) -> None:
        self.model_dir = Path(model_dir)
        self._models: dict[str, Any] = {}       # device -> KModel
        self._pipelines: dict[str, Any] = {}     # lang_code -> KPipeline (no model)
        self._lock = threading.Lock()
        self._ready = False

    @property
    def loaded(self) -> bool:
        return self._ready

    def load(self) -> None:
        """Verify the pinned model files are present (the gateway fetched them already)."""
        from omnia_infer.engines.worker.pinned_files import PinnedFiles

        PinnedFiles(self.model_dir).verify(MODEL_FILES)
        self._ready = True

    def speak(self, text: str, voice: str, *, lang_code: str = "", speed: float = 1.0,
             device: str = "auto") -> bytes:
        if voice not in VOICE_FILES:
            raise RequestError(f"unknown Kokoro voice {voice!r}")
        from omnia_infer.engines.worker.pinned_files import PinnedFiles

        voice_path = self.model_dir / "voices" / f"{voice}.pt"
        PinnedFiles(self.model_dir / "voices").verify({f"{voice}.pt": VOICE_FILES[voice]})
        with self._lock:
            pcm = self._infer(text, str(voice_path), lang_code or voice[:1], speed, device)
        if not pcm:
            raise RequestError("nothing to speak in this text")
        return pcm

    def _infer(self, text: str, voice_path: str, lang_code: str, speed: float,
              device: str) -> bytes:
        import numpy as np
        import torch
        from kokoro import KModel, KPipeline

        self.shorten_espeak_data()

        resolved = resolve_device(device, cuda=torch.cuda.is_available(),
                                  mps=torch.backends.mps.is_available())
        model = self._models.get(resolved)
        if model is None:
            # The same generated names load() verified (one manifest row, D39).
            model = KModel(repo_id=REPO_ID, config=str(self.model_dir / CONFIG_FILE),
                           model=str(self.model_dir / CHECKPOINT_FILE))
            model = self._models[resolved] = model.to(resolved).eval()
        pipeline = self._pipelines.get(lang_code)
        if pipeline is None:
            pipeline = KPipeline(lang_code=lang_code, repo_id=REPO_ID, model=False)
            self._pipelines[lang_code] = pipeline
        chunks = [result.audio.detach().cpu().numpy() for result in
                 pipeline(text, voice=voice_path, speed=speed, model=model)
                 if result.audio is not None]
        if not chunks:
            return b""
        audio = np.clip(np.concatenate(chunks), -1.0, 1.0)
        return bytes((audio * 32767.0).astype("<i2").tobytes())

    @staticmethod
    def shorten_espeak_data() -> None:
        """misaki points phonemizer at ``espeakng_loader``'s data folder, deep in the env's
        site-packages, when it is imported: point it at a short path instead (before the first
        pipeline phonemizes anything)."""
        import espeakng_loader
        import misaki.espeak  # noqa: F401 - sets the long path, overridden below
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_data_path(
            str(EspeakDataPath().short(Path(espeakng_loader.get_data_path()))))


class PiperWorker:
    """One piper voice, loaded once; ``speak`` returns raw 16-bit PCM for
    :class:`~omnia_infer.engines.tts.worker.encoder.AudioEncoder` to wrap."""

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self._voice: Any = None

    @property
    def loaded(self) -> bool:
        return self._voice is not None

    @property
    def sample_rate(self) -> int:
        config = getattr(self._voice, "config", None)
        return int(getattr(config, "sample_rate", 22050)) if config is not None else 22050

    def load(self) -> None:
        if not Path(self.model_path).is_file():
            raise RequestError(f"no piper voice at {self.model_path}")
        from piper import PiperVoice
        from piper.phonemize_espeak import ESPEAK_DATA_DIR

        self._voice = PiperVoice.load(self.model_path,
                                      espeak_data_dir=EspeakDataPath().short(ESPEAK_DATA_DIR))

    def speak(self, text: str, voice: str = "", *, speed: float = 1.0) -> bytes:
        """``voice`` says nothing here: a Piper model is one voice. ``speed`` stretches the
        voice's own pace, for this call only."""
        if not text.strip():
            raise RequestError("nothing to speak in this text")
        pace = None
        if speed != 1.0:
            from piper.config import SynthesisConfig

            own = getattr(getattr(self._voice, "config", None), "length_scale", None) or 1.0
            pace = SynthesisConfig(length_scale=own / speed)
        return b"".join(chunk.audio_int16_bytes
                        for chunk in self._voice.synthesize(text, syn_config=pace))


class VietTtsWorker:
    """One viet-tts model, loaded once; ``speak`` returns raw 16-bit PCM samples.

    Serving viet-tts through the common worker front needs the package's in-process synthesis
    call, which is not pinned by any byte-for-byte source in this repository (§7): this makes
    the best-effort call the project's own README documents and surfaces any mismatch as a clear
    ``engine_error`` rather than a crash — confirm the exact call on a real machine.
    """

    #: viet-tts' own default sample rate (24 kHz); verify against the installed package.
    sample_rate = 24000

    def __init__(self, model_dir: str) -> None:
        self.model_dir = Path(model_dir)
        self._tts: Any = None

    @property
    def loaded(self) -> bool:
        return self._tts is not None

    def load(self) -> None:
        try:
            from viettts.tts import TTS
        except ImportError as exc:
            raise RequestError(f"the viettts package is not importable: {exc}") from exc
        self._tts = TTS(model_dir=str(self.model_dir)) if self.model_dir.is_dir() else TTS()

    def speak(self, text: str, voice: str, *, speed: float = 1.0) -> bytes:
        if not text.strip():
            raise RequestError("nothing to speak in this text")
        try:
            import numpy as np

            samples = self._tts.tts(text, voice=voice, speed=speed)
            array = np.asarray(samples, dtype=np.float32).reshape(-1)
            return bytes((np.clip(array, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
        except Exception as exc:  # noqa: BLE001 - a package-version mismatch, said plainly
            raise RequestError(f"viet-tts synthesis failed: {type(exc).__name__}: {exc}") from exc
