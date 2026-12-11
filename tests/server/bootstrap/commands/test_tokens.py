"""``omnia-infer token --node``: a node's token lives in its own store (never a client's), is
listed, rotated (the old one kept for ``--grace-minutes``) and revoked there; ``--admin`` means
nothing for a node."""

from __future__ import annotations

import json

from omnia_infer.cli import CommandLine
from omnia_infer.core.home import HomeLayout
from omnia_infer.server.services.tenancy.tokens import TokenStore


def _run(tmp_path, capsys, *argv):
    code = CommandLine().run(["token", *argv, "--home", str(tmp_path)])
    return code, capsys.readouterr()


def test_a_node_token_is_issued_into_the_nodes_store(tmp_path, capsys):
    code, out = _run(tmp_path, capsys, "issue", "gpu-b", "--node")
    token = out.out.strip()
    home = HomeLayout(tmp_path)
    assert code == 0 and "node 'gpu-b'" in out.err
    assert TokenStore(home.node_tokens_file).verify(token).name == "gpu-b"
    assert TokenStore(home.tokens_file).verify(token) is None
    code, out = _run(tmp_path, capsys, "list", "--node")
    assert code == 0 and "gpu-b" in out.out
    assert "gpu-b" not in _run(tmp_path, capsys, "list")[1].out


def test_rotate_keeps_the_old_token_for_its_grace(tmp_path, capsys):
    old = _run(tmp_path, capsys, "issue", "gpu-b", "--node")[1].out.strip()
    code, out = _run(tmp_path, capsys, "rotate", "gpu-b", "--node", "--grace-minutes", "5")
    new = out.out.strip()
    store = TokenStore(HomeLayout(tmp_path).node_tokens_file)
    assert code == 0 and new != old and "5 more minute" in out.err
    assert store.verify(old).name == store.verify(new).name == "gpu-b"
    code, out = _run(tmp_path, capsys, "rotate", "gpu-b", "--node", "--grace-minutes", "0")
    assert code == 0 and store.verify(new) is None
    assert _run(tmp_path, capsys, "revoke", "gpu-b", "--node")[0] == 0
    assert store.verify(out.out.strip()) is None


def test_what_rotate_and_node_refuse(tmp_path, capsys):
    code, out = _run(tmp_path, capsys, "rotate", "nobody")
    assert code == 1 and json.loads(out.out)["code"] == "token"
    code, out = _run(tmp_path, capsys, "rotate", "x", "--grace-minutes", "-1")
    assert code == 2
    code, out = _run(tmp_path, capsys, "issue", "gpu-b", "--node", "--admin")
    assert code == 2 and "no --admin" in json.loads(out.out)["message"]


def test_scope_and_tenant_on_issue_set_and_list(tmp_path, capsys):
    code, out = _run(tmp_path, capsys, "issue", "app", "--scope", "infer.text", "--scope",
                     "models.read", "--tenant", "team-a")
    token = out.out.strip()
    store = TokenStore(HomeLayout(tmp_path).tokens_file)
    assert code == 0 and store.verify(token).tenant == "team-a"
    assert store.verify(token).scopes == {"infer.text", "models.read"}
    listed = _run(tmp_path, capsys, "list")[1].out
    assert "infer.text, models.read" in listed and "tenant team-a" in listed
    code, out = _run(tmp_path, capsys, "set", "app", "--tenant", "team-b")
    assert code == 0 and store.verify(token).tenant == "team-b"
    code, out = _run(tmp_path, capsys, "set", "app", "--scope", "use")
    assert code == 0 and store.verify(token).scopes == {"use"}


def test_what_set_scope_and_tenant_refuse(tmp_path, capsys):
    code, out = _run(tmp_path, capsys, "issue", "gpu-b", "--node", "--tenant", "t")
    assert code == 2 and "no --scope or --tenant" in json.loads(out.out)["message"]
    code, out = _run(tmp_path, capsys, "issue", "gpu-b", "--node", "--scope", "use")
    assert code == 2
    code, out = _run(tmp_path, capsys, "set", "app")
    assert code == 2 and "--scope and/or --tenant" in json.loads(out.out)["message"]
    code, out = _run(tmp_path, capsys, "set", "nobody", "--tenant", "t")
    assert code == 1 and json.loads(out.out)["code"] == "token"
    code, out = _run(tmp_path, capsys, "issue", "x", "--scope", "everything")
    assert code == 1 and "unknown scope" in json.loads(out.out)["message"]
