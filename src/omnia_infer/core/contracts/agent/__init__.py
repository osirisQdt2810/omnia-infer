"""What the coordinator and a machine's agent say to each other.

    gauges.py       How busy an engine says it is, in one form for all engines.
    launch.py       What to run for one copy of a model, and how to see that it is ready.
    messages.py     The facts they exchange: devices, running copies, an order to load.
    node.py         What the coordinator may ask of an agent: its devices, start this, stop that.
    protocol.py     The same messages as they travel between machines.
    supervising.py  What every agent does alike, in this process or on another machine.
"""
