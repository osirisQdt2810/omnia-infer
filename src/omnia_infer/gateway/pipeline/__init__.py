"""One request, step by step, from the door to the last word.

    inference.py  The ``/v1`` surface's application layer: no FastAPI, no httpx in its own
                  signatures.
    dispatch.py   Asks for a place, sends the request there, gives the place back.
    forwarding/   The way to the engine and back.
"""
