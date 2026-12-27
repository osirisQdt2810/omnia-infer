"""The running copies of one model, and their waiting rooms.

    fairness.py       Whose request leaves the waiting room next, and who gives up a place.
    pool.py           All copies of one model; starts another one when every copy is full.
    replica.py        One copy: starting, running, idle or stopped.
    request_queue.py  The waiting room in front of one copy.
"""
