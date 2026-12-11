"""A gateway's quota side in its own process (D16, D24): what the swap test runs through
``OMNIA_INFER_QUOTA_GATEWAY_COMMAND``, the gateway process contract of
``contracts/conformance/quota/v1/README.md``.

    gateway.py   RemoteQuotaSource (the one HTTP lease client, test only until 0.18) and the
                 JSON lines a QuotaGate answers on stdin/stdout
    __main__.py  python -m tests.fakes.quota_gateway --url U --id G
"""
