"""Used by: qkv4, qmvadd4, qmlp4. ``RowGrid``: the grid of a kernel built on ``parallel_rows.h``."""

from __future__ import annotations

from typing import ClassVar


class RowGrid:
    """The grid of a split-k kernel for an ``(n, k)`` matrix:
    ``(rows per threadgroup, simdgroups per threadgroup, values a thread reads per chunk)``,
    from chains of Qwen3 4B's real MLP and attention blocks on an M4: the wide matrices (an
    MLP's gate and up together, an lm_head) two rows by four simdgroups, the long ones (down,
    o_proj) two rows by eight, the rest (q, k and v together) four rows by eight."""

    WIDE: ClassVar[tuple[int, int, int]] = (2, 4, 16)
    LONG: ClassVar[tuple[int, int, int]] = (2, 8, 16)
    OTHER: ClassVar[tuple[int, int, int]] = (4, 8, 16)

    @classmethod
    def of(cls, n: int, k: int) -> tuple[int, int, int]:
        if n >= 8192:
            return cls.WIDE
        if k >= 4096:
            return cls.LONG
        return cls.OTHER
