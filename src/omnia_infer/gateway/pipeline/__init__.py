"""One request, step by step, from the door to the last word.

    inference.py     The ``/v1`` surface's application layer: no FastAPI, no httpx in its own
                     signatures.
    sender.py        Sends the request to the chosen copy of the model.
    stream_relay.py  Passes a streamed answer on, piece by piece, as step 4.
"""
