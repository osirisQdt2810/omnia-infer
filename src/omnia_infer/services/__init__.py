"""The application layer: no FastAPI, no httpx in a signature anywhere here.

    failures.py     InferFailure and its subclasses (§2.8's error model)
    pool_builder.py WorkerPoolBuilder: the Protocol a concrete factory (built in ``bootstrap``,
                    which this layer never imports) satisfies structurally
    inference/      the ``/v1`` surface's logic
    admin/          the server's own resources
    jobs/           long work with progress and cancel
"""
