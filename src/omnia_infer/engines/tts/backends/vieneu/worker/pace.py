"""``Pace``: the same speech, slower or faster, at the pitch it has."""

from __future__ import annotations

from typing import Any


class Pace:
    """ffmpeg's ``atempo``, through PyAV: the model itself speaks at one pace."""

    @staticmethod
    def of(sound: Any, sample_rate: int, speed: float) -> Any:
        """``sound`` (float32 samples of one channel) at ``speed`` times its pace, 0.5 or more."""
        import av
        import numpy as np

        if speed == 1 or not len(sound):
            return sound
        graph = av.filter.Graph()
        graph.link_nodes(
            graph.add_abuffer(sample_rate=sample_rate, format="flt", layout="mono"),
            graph.add("atempo", str(speed)), graph.add("abuffersink")).configure()
        frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(sound)[None], "flt", "mono")
        frame.sample_rate = sample_rate
        graph.push(frame)
        graph.push(None)
        heard = []
        while True:
            try:
                heard.append(graph.pull().to_ndarray().reshape(-1))
            except (av.EOFError, av.BlockingIOError):
                return np.concatenate(heard) if heard else sound[:0]
