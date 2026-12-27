"""The front door: who may ask, how much, and the way there and back.

    metrics.py  Counts requests, how fast they were answered, and the refusals.
    api/        The public web address.
    link/       How a separate gateway process reaches the coordinator.
    live/       Live audio, while the person is still speaking.
    pipeline/   One request, step by step, from the door to the last word.
    quota/      A tenant's limits, checked at the door.
    workers/    Several gateway processes side by side, for busy servers.
"""
