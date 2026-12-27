"""``SentenceEmbedder``: sentence vectors from a model's own ONNX export.

Tokenise, run, mean-pool (attention-masked), L2-normalise: the same four steps the sentence-
transformers library performs, done directly against the export so this worker needs only
``onnxruntime``, ``tokenizers`` and ``numpy``.
"""

from __future__ import annotations

from typing import Any

from omnia_infer.engines.embeddings.backends.sentence_onnx.worker.pins import MODEL_FILES
from omnia_infer.engines.embeddings.worker.base import Embedder
from omnia_infer.engines.worker.server import RequestError

MAX_TEXTS = 256
MAX_CHARS = 4000


class SentenceEmbedder(Embedder):
    _loaded: Any = None

    @property
    def loaded(self) -> bool:
        return self._loaded is not None

    def load(self) -> None:
        from omnia_infer.engines.worker.assets.pinned_files import PinnedFiles

        PinnedFiles(self.model_dir).verify(MODEL_FILES[self.model_id])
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
        import numpy as np

        tokenizer, session = self._loaded
        encoded = tokenizer.encode_batch([text[:MAX_CHARS] for text in texts])
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        taken = {node.name for node in session.get_inputs()}
        hidden = session.run(None, {k: v for k, v in feeds.items() if k in taken})[0]
        weights = mask[..., None].astype(np.float32)
        pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
        norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
        return [[float(x) for x in row] for row in (pooled / norms)]
