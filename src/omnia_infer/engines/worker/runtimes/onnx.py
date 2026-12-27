"""``OnnxFile``: one ONNX model on ONNX Runtime. onnxruntime is imported inside the method only."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any


@dataclasses.dataclass(frozen=True)
class OnnxFile:
    path: Path
    #: The threads one run takes; 0: ONNX Runtime's own choice.
    threads: int = 0

    def on_the_processor(self) -> Any:
        """Its ``InferenceSession``; several threads may run it at once."""
        import onnxruntime

        options = onnxruntime.SessionOptions()
        if self.threads:
            options.intra_op_num_threads = options.inter_op_num_threads = self.threads
        return onnxruntime.InferenceSession(str(self.path), options,
                                            providers=["CPUExecutionProvider"])
