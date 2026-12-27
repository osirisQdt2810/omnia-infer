"""Cuts prompts here, in helper processes, so that nothing waits.

    files.py     Finds the model's own cutting rules on the disk.
    local.py     Cuts the prompt here, with the model's own rules.
    pool.py      Keeps helper processes for this work, so the server never waits for it.
    render.py    Writes a chat out as the one long text the model will read.
    segments.py  Remembers pieces that were cut before, such as a long shared beginning.
"""
