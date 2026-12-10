"""A route-table reader in its own process (D16, D20): what the swap test runs through
``OMNIA_INFER_ROUTE_READER_COMMAND``, the reader process contract of
``contracts/conformance/routing/v1/README.md``.

    reader.py    RouteReader: long-polls ``Watch``, keeps the newest table, routes with
                 ``RouteChooser``, and answers JSON lines on stdin/stdout
    __main__.py  python -m tests.fakes.route_reader --url U
"""
