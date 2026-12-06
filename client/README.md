# omnia-infer-client

The omnia-infer API contract, as a standalone, stdlib-only distribution: every request and
response shape (`omnia_infer_client.schemas`), the stable error codes (`omnia_infer_client.errors`),
a tolerant codec (`omnia_infer_client.codec`), every path (`omnia_infer_client.api_paths`) and a
small HTTP client (`omnia_infer_client.client`, `.admin_client`) behind an injectable `Transport`.

It has **no third-party dependencies**, so it can be vendored into environments that cannot take
FastAPI or httpx — Omnia vendors it into `vendor/universal/` and imports it lazily. The server
distribution (`omnia-infer`, in `../src/omnia_infer/`) depends on this package and shares its
version number; a test in the server's own suite fails the build when they differ.

See the repository root `README.md` for what omnia-infer is.
