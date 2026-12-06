"""``KokoroWorker``: Kokoro-82M, 54 English voices — moved from Omnia's ``kokoro_server.py``.

Pin tables (repo, revision, every file's exact size and SHA-256) copied byte for byte: fetched by
the gateway's own ``install/fetch`` before this worker is ever started (ADR-029's rules, now the
gateway's), not by this worker — ``PinnedFiles.verify`` only checks what the fetch already put on
disk.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

REPO_ID = "hexgrad/Kokoro-82M"
#: The one revision every file is fetched at.
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
SAMPLE_RATE = 24000

#: ``filename -> (bytes, sha256)`` for the model itself.
MODEL_FILES: dict[str, tuple[int, str]] = {
    "config.json": (2351, "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f"),
    "kokoro-v1_0.pth": (327212226,
                       "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4"),
}

#: ``voice -> (bytes, sha256)`` for every English voice at :data:`REVISION` (~0.5 MB each).
VOICE_FILES: dict[str, tuple[int, str]] = {
    "af_alloy": (523425, "6d877149dd8b348fbad12e5845b7e43d975390e9f3b68a811d1d86168bef5aa3"),
    "af_aoede": (523425, "c03bd1a4c3716c2d8eaa3d50022f62d5c31cfbd6e15933a00b17fefe13841cc4"),
    "af_bella": (523425, "8cb64e02fcc8de0327a8e13817e49c76c945ecf0052ceac97d3081480e8e48d6"),
    "af_heart": (523425, "0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff"),
    "af_jessica": (523435, "cdfdccb8cc975aa34ee6b89642963b0064237675de0e41a30ae64cc958dd4e87"),
    "af_kore": (523420, "8bfbc512321c3db49dff984ac675fa5ac7eaed5a96cc31104d3a9080e179d69d"),
    "af_nicole": (523430, "c5561808bcf5250fe8c5f5de32caf2d94f27e57e95befdb098c5c85991d4c5da"),
    "af_nova": (523420, "e0233676ddc21908c37a1f102f6b88a59e4e5c1bd764983616eb9eda629dbcd2"),
    "af_river": (523425, "e149459bd9c084416b74756b9bd3418256a8b839088abb07d463730c369dab8f"),
    "af_sarah": (523425, "49bd364ea3be9eb3e9685e8f9a15448c4883112a7c0ff7ab139fa4088b08cef9"),
    "af_sky": (523351, "c799548aed06e0cb0d655a85a01b48e7f10484d71663f9a3045a5b9362e8512c"),
    "am_adam": (523420, "ced7e284aba12472891be1da3ab34db84cc05cc02b5889535796dbf2d8b0cb34"),
    "am_echo": (523420, "8bcfdc852bc985fb45c396c561e571ffb9183930071f962f1b50df5c97b161e8"),
    "am_eric": (523420, "ada66f0eefff34ec921b1d7474d7ac8bec00cd863c170f1c534916e9b8212aae"),
    "am_fenrir": (523430, "98e507eca1db08230ae3b6232d59c10aec9630022d19accac4f5d12fcec3c37a"),
    "am_liam": (523420, "c82550757ddb31308b97f30040dda8c2d609a9e2de6135848d0a948368138518"),
    "am_michael": (523435, "9a443b79a4b22489a5b0ab7c651a0bcd1a30bef675c28333f06971abbd47bd37"),
    "am_onyx": (523420, "e8452be16cd0f6da7b4579eaf7b1e4506e92524882053d86d72b96b9a7fed584"),
    "am_puck": (523420, "dd1d8973f4ce4b7d8ae407c77a435f485dabc052081b80ea75c4f30b84f36223"),
    "am_santa": (523425, "7f2f7582fa2b1f160e90aafe6d0b442a685e773608b6667e545d743b073e97a7"),
    "bf_alice": (523425, "d292651b6af6c0d81705c2580dcb4463fccc0ff7b8d618a471dbb4e45655b3f3"),
    "bf_emma": (523420, "d0a423deabf4a52b4f49318c51742c54e21bb89bbbe9a12141e7758ddb5da701"),
    "bf_isabella": (523440, "cdd4c37003805104d1d08fb1e05855c8fb2c68de24ca6e71f264a30aaa59eefd"),
    "bf_lily": (523420, "6e09c2e481e2d53004d7e5ae7d3a325369e130a6f45c35a6002de75084be9285"),
    "bm_daniel": (523430, "fc3fce4e9c12ed4dbc8fa9680cfe51ee190a96444ce7c3ad647549a30823fc5d"),
    "bm_fable": (523425, "d44935f3135257a9064df99f007fc1342ff1aa767552b4a4fa4c3b2e6e59079c"),
    "bm_george": (523430, "f1bc812213dc59774769e5c80004b13eeb79bd78130b11b2d7f934542dab811b"),
    "bm_lewis": (523425, "b5204750dcba01029d2ac9cec17aec3b20a6d64073c579d694a23cb40effbd0e"),
}


class RequestError(ValueError):
    """A request this worker refuses (unknown voice, nothing to speak)."""


def resolve_device(requested: str, *, cuda: bool, mps: bool) -> str:
    """``auto`` is CUDA when there is one, else the CPU (MPS measured slower, Omnia's own
    measurement: skipped unless explicitly asked for — needs reconfirming on current torch/MPS,
    §7)."""
    available = {"cpu": True, "cuda": cuda, "mps": mps}
    if requested in available:
        return requested if available[requested] else "cpu"
    return "cuda" if cuda else "cpu"


class KokoroWorker:
    """One Kokoro model, loaded once; ``speak`` returns raw 16-bit PCM samples."""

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
        from omnia_infer.workers.common import PinnedFiles

        PinnedFiles(self.model_dir).verify(MODEL_FILES)
        self._ready = True

    def speak(self, text: str, voice: str, *, lang_code: str = "", speed: float = 1.0,
             device: str = "auto") -> bytes:
        if voice not in VOICE_FILES:
            raise RequestError(f"unknown Kokoro voice {voice!r}")
        from omnia_infer.workers.common import PinnedFiles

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

        resolved = resolve_device(device, cuda=torch.cuda.is_available(),
                                  mps=torch.backends.mps.is_available())
        model = self._models.get(resolved)
        if model is None:
            model = KModel(repo_id=REPO_ID, config=str(self.model_dir / "config.json"),
                           model=str(self.model_dir / "kokoro-v1_0.pth"))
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
