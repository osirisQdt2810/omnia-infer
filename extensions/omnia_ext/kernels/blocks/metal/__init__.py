"""Blocks for Apple chips, one folder per kind of work. A kernel names those it needs, in order
(``MetalSource``); a header cannot include another one, and says when it needs one before it.

    arithmetic/    pieces that calculate
    quantization/  pieces that read numbers stored in fewer bits
    threading/     pieces that share the work among threads
"""
