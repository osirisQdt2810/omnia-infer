"""Decides what runs where: loading, queues, graphics cards, unloading.

    admission.py      The door: gives each request its place, whoever asks.
    kv_feed.py        Tells the router what each engine has in its prompt cache.
    metrics.py        Counts waiting times, loads and cache hits.
    model_manager.py  Knows every model in use, and brings each request to that model's copies.
    publisher.py      Keeps the list of running copies up to date for the gateways.
    admin/            The admin pages, one folder per page: its addresses, and what they do.
    agents/           How the coordinator keeps in touch with agents, here and on other machines.
    gateways/         How the coordinator answers gateways that run as separate processes.
    models/           Which models can serve here.
    placement/        Which graphics card a model goes to.
    quota/            The one book of every tenant's allowance.
    replicas/         The running copies of one model, and their waiting rooms.
"""
