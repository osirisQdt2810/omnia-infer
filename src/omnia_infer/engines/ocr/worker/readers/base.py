"""What a text reader is: one ``Reader`` subclass per way of reading a page, and the selector
that picks one (1.6, D51).

    Reader          the ABC: ``available``, ``load``, ``read`` a page image into lines
    READERS, register_reader
                    ``--reader`` name -> Reader subclass
    ReaderSelector  ``--reader`` (``OMNIA_INFER_OCR_READER``) -> the reader this machine runs
    CHOICES         what ``--reader`` may pick

Two readers, one contract: the model reader (PP-OCRv6 on ONNX Runtime, ``rapidocr``) runs on
every platform; the native one (Apple's Vision framework, ``apple_vision``) only on macOS,
where it reads a page several times faster at about the same accuracy (``scripts/bench/
ocr_engines.py``). ``auto`` takes the native reader where it loads, else the model.

The worker's venv holds no ``omnia_infer.core.registry``, so the registry is a plain mapping
with a decorator, as the speech worker's is.
"""

from __future__ import annotations

import abc
import sys
from pathlib import Path
from typing import Any, Callable, ClassVar, TypeVar

from omnia_infer.engines.ocr.worker.layout.geometry import TextLine

#: ``--reader``'s values: ``auto`` (the native reader where this machine has one, else the
#: model), ``native`` (the same, with a warning where there is none) or ``model`` (always the
#: model reader).
CHOICES = ("auto", "native", "model")


class Reader(abc.ABC):
    """One way of reading text off a page image, in one worker."""

    #: Its registry name (``register_reader`` sets it): the reply's ``reader``.
    name: ClassVar[str] = ""
    #: Whether it is a platform's native reader (``--reader native`` picks it).
    native: ClassVar[bool] = False
    #: The languages it reads (ISO 639-1); a request for another is refused.
    languages: ClassVar[tuple[str, ...]] = ("en",)

    def __init__(self, model_dir: Path) -> None:
        #: The model's weights folder (the model reader's ONNX files); a native reader has none.
        self.model_dir = model_dir

    @classmethod
    def available(cls) -> bool:
        """Whether this machine can run it (its packages import, its platform is this one)."""
        return True

    @property
    @abc.abstractmethod
    def loaded(self) -> bool:
        """Whether :meth:`load` has finished."""

    @abc.abstractmethod
    def load(self) -> None:
        """Load what it reads with, once, before the first request (the worker's load thread)."""

    @abc.abstractmethod
    def read(self, image: Any, language: str) -> tuple[TextLine, ...]:
        """The lines on ``image`` (a PIL image in RGB), in any order, each with its words, box,
        confidence and slope, in the image's pixels."""


R = TypeVar("R", bound=type)

#: ``--reader`` name -> Reader subclass (each subpackage registers itself on import).
READERS: dict[str, type[Reader]] = {}


def register_reader(name: str) -> Callable[[R], R]:
    def decorate(cls: R) -> R:
        cls.name = name
        READERS[name] = cls
        return cls
    return decorate


class ReaderSelector:
    """``--reader``'s choice -> the reader this machine runs, saying so in the model's log when
    a choice cannot be had."""

    def __init__(self, choice: str, model_dir: Path) -> None:
        self.choice = choice
        self.model_dir = model_dir

    def select(self) -> Reader:
        natives = [cls for cls in READERS.values() if cls.native and cls.available()]
        if self.choice in ("auto", "native") and natives:
            return natives[0](self.model_dir)
        if self.choice == "native":
            print("--reader native: no native reader runs here; reading with the model",
                  file=sys.stderr, flush=True)
        model = next(cls for cls in READERS.values() if not cls.native)
        return model(self.model_dir)
