"""What the boxes say to each other, one folder per conversation.

    envelope.py  Sends one message after another over a connection, each with its length.
    wire.py      Writes and reads the messages as JSON, exactly as the contracts define them.
    agent/       What the coordinator and a machine's agent say to each other.
    gateway/     The same questions as messages, for a gateway in a process of its own.
    kv/          News of what is in an engine's prompt cache.
    quota/       A tenant's allowance, handed out in small portions.
    routing/     The list of running copies, and where each one is.
    admission/   Asking for a place, and every way of saying "not now".
    engine/      What it takes to start an engine, and to see how it is doing.
"""
