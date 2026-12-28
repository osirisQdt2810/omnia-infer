"""``Envelope``'s property over seeded random streams (500 cases): a stream of frames, split
into reads anywhere, reads as the same payloads, then a clean end."""

from __future__ import annotations

import asyncio
import random

from omnia_infer.core.contracts.envelope import Envelope

CASES = 500


async def test_any_split_of_a_frame_stream_decodes_the_same():
    rng = random.Random(18)
    for _case in range(CASES):
        payloads = [bytes(rng.randrange(256) for _ in range(rng.choice((0, 1, 5, 40, 300))))
                    for _ in range(rng.randint(0, 6))]
        data = b"".join(Envelope.frame(p) for p in payloads)
        cuts = sorted(rng.randint(0, len(data)) for _ in range(rng.randint(0, 8)))
        reader = asyncio.StreamReader()
        for start, end in zip([0, *cuts], [*cuts, len(data)], strict=True):
            reader.feed_data(data[start:end])
        reader.feed_eof()
        read = []
        while (payload := await Envelope.read(reader)) is not None:
            read.append(payload)
        assert read == payloads
