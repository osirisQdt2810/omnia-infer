"""``MetalMemory``: what MLX takes of a Mac's memory, which every program there shares. mlx is
imported inside the methods only."""

from __future__ import annotations

_MIB = 1024 * 1024


class MetalMemory:
    @staticmethod
    def cap_cache(mib: int) -> None:
        """Keep at most ``mib`` in MLX's buffer cache beyond what is in use, so that the process
        stays near its declared need between requests."""
        import mlx.core as mx

        mx.set_cache_limit(mib * _MIB)

    @staticmethod
    def peak_mib() -> int:
        """The most it took at once so far."""
        import mlx.core as mx

        return int(mx.get_peak_memory() // _MIB)
