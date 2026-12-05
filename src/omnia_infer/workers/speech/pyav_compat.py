"""Keeping faster-whisper's audio decoding working across PyAV versions."""

from __future__ import annotations

from typing import Any


class PyAvCompat:
    """Lets ``av.open`` take the ``metadata_errors`` keyword PyAV 19 dropped."""

    #: The attribute :meth:`patch` sets on its wrapper, so a second call can recognise it.
    MARKER = "_omnia_metadata_errors_compat"

    @classmethod
    def patch(cls, av: Any) -> None:
        """Wrap ``av.open`` so a refused ``metadata_errors`` keyword is retried without it.

        faster-whisper's ``decode_audio`` opens every recording with ``av.open(...,
        metadata_errors="ignore")``; PyAV 19 removed that keyword, and every transcription failed
        with a TypeError. When PyAV refuses it, the call is retried without it; a PyAV that takes
        it gets the call unchanged, and any other TypeError propagates. Idempotent.
        """
        original = av.open
        if getattr(original, cls.MARKER, False):
            return

        def open_compat(*args: Any, **kwargs: Any) -> Any:
            try:
                return original(*args, **kwargs)
            except TypeError as exc:
                if "metadata_errors" not in kwargs or "metadata_errors" not in str(exc):
                    raise
                kwargs.pop("metadata_errors")
                return original(*args, **kwargs)

        setattr(open_compat, cls.MARKER, True)
        av.open = open_compat
