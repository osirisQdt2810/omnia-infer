"""Measures how fast a server answers.

    command.py   The `bench` command.
    endpoint.py  The server being measured.
    plan.py      What a measurement will do, checked before it starts.
    report.py    Prints the results.
    runner.py    Sends the requests, several at a time.
    summary.py   Sums it up: usual times, slowest times, and how much was written per second.
    timing.py    Times one request, word by word.
    workload.py  What each test request says.
"""
