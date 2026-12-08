"""Grouping: everything that turns a pinned model into a running one, and measures it.

    engines/   L2 · what an engine is (imports only core, devices)
    catalog/   L2 · what may be downloaded, and what this server offers
    install/   L3 · preparing an engine's env and fetching weights; never imports serving
    serving/   L3 · running models; never imports install
    bench/     L1 · measuring an OpenAI-compatible endpoint, from outside; imports only core
               and client
"""
