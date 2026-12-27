"""The running copies of one model, and their waiting rooms.

    pool.py           All copies of one model; starts another one when every copy is full.
    replica.py        One copy: starting, running, idle or stopped.
    request_queue.py  The waiting room in front of one copy.
"""
