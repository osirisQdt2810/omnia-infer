"""The application layer: no FastAPI, no httpx in a signature anywhere here.

    failures.py  InferFailure and its subclasses (§2.8's error model)
    inference/   the ``/v1`` surface's logic
    admin/       the server's own resources
    jobs/        long work with progress and cancel
"""
