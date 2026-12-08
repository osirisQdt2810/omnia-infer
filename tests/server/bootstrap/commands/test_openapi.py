"""``omnia-infer openapi``: prints this gateway's OpenAPI contract as JSON (the snapshot that
contract must stay in sync with is ``tests/architecture/test_openapi_snapshot.py``)."""

from __future__ import annotations

import json

from omnia_infer import cli


def test_openapi_prints_a_json_document_with_the_known_routes(tmp_path, capsys):
    code = cli.main(["openapi", "--home", str(tmp_path)])
    assert code == 0
    schema = json.loads(capsys.readouterr().out)
    assert "/v1/chat/completions" in schema["paths"]
    assert "/admin/models/{model_id}/fetch" in schema["paths"]
    assert "/admin/selection" not in schema["paths"]


def test_openapi_needs_no_existing_home(tmp_path, capsys):
    """An operator can generate the contract before ever running ``init``."""
    home = tmp_path / "never-initialised"
    assert not home.exists()
    code = cli.main(["openapi", "--home", str(home)])
    assert code == 0
    assert home.is_dir()  # Container's own home.ensure(), same as every other command
