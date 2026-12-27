"""Pieces of kernel code that several operations put together, by the chip they are for.

    metal/  for Apple chips

A block's first line names the operations that use it (``Used by: ...``); a test compares that with
the sources. One with a single user belongs in that operation's own folder.
"""
