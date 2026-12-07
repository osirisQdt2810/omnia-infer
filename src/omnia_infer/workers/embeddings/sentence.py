"""``SentenceWorker``: sentence vectors from all-MiniLM-L6-v2 — moved from Omnia's
``speech_server.py`` ``Embedder``, pins copied byte for byte.

Tokenise, run, mean-pool (attention-masked), L2-normalise: the same four steps the sentence-
transformers library performs, done directly against the ONNX export so this worker needs only
``onnxruntime``, ``tokenizers`` and ``numpy``.

Holds: ``RequestError``, ``SentenceWorker``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

MAX_TEXTS = 256
MAX_CHARS = 4000

#: ``path -> (bytes, sha256)`` for all-MiniLM-L6-v2's own ONNX export (~90 MB).
EMBEDDING_MODEL_FILES: dict[str, tuple[int, str]] = {
    "tokenizer.json": (466247, "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
    "onnx/model.onnx": (90405214,
                       "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
}


class RequestError(ValueError):
    """A request this worker refuses (bad input shape, too many texts)."""


class SentenceWorker:
    def __init__(self, model_dir: str) -> None:
        self.model_dir = Path(model_dir)
        self._loaded: Any = None

    @property
    def loaded(self) -> bool:
        return self._loaded is not None

    def load(self) -> None:
        from omnia_infer.workers.pinned_files import PinnedFiles

        PinnedFiles(self.model_dir).verify(EMBEDDING_MODEL_FILES)
        import onnxruntime
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        tokenizer.enable_truncation(max_length=256)
        tokenizer.enable_padding()
        session = onnxruntime.InferenceSession(str(self.model_dir / "onnx" / "model.onnx"),
                                              providers=["CPUExecutionProvider"])
        self._loaded = (tokenizer, session)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if len(texts) > MAX_TEXTS:
            raise RequestError(f"at most {MAX_TEXTS} texts per request")
        if not texts:
            return []
        tokenizer, session = self._loaded
        return self._run(tokenizer, session, [t[:MAX_CHARS] for t in texts])

    @staticmethod
    def _run(tokenizer: Any, session: Any, texts: list[str]) -> list[list[float]]:
        import numpy as np

        encoded = tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        wanted = {node.name for node in session.get_inputs()}
        if "token_type_ids" in wanted:
            feeds["token_type_ids"] = np.zeros_like(ids)
        hidden = session.run(None, {k: v for k, v in feeds.items() if k in wanted})[0]
        weights = mask[..., None].astype(np.float32)
        pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
        norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
        return [[float(x) for x in row] for row in (pooled / norms)]
