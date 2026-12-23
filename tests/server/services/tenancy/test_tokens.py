"""The token store: hashed, private, revocable at once."""

from __future__ import annotations

import json
import os
import stat

import pytest

from omnia_infer.server.services.tenancy.tokens import GRANTS, Permission, TokenStore
from tests.helpers import posix_only


def test_an_issued_token_verifies_under_its_name(tmp_path):
    store = TokenStore(tmp_path / "tokens.json")
    token = store.issue("laptop")
    holder = store.verify(token)
    assert holder is not None and holder.name == "laptop" and not holder.admin
    assert store.verify(token + "x") is None
    assert store.verify("") is None


@posix_only
def test_the_file_holds_hashes_only_and_is_private(tmp_path):
    path = tmp_path / "tokens.json"
    token = TokenStore(path).issue("a")
    assert token not in path.read_text()
    assert json.loads(path.read_text())["tokens"][0]["sha256"]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_revoking_takes_effect_without_a_restart(tmp_path):
    path = tmp_path / "tokens.json"
    gateway = TokenStore(path)          # what the running gateway holds
    token = TokenStore(path).issue("a")
    assert gateway.verify(token).name == "a"
    assert TokenStore(path).revoke("a")  # the script, a separate process
    assert gateway.verify(token) is None


def test_a_revocation_is_seen_even_within_one_timestamp_tick(tmp_path):
    """Two writes can land inside one mtime tick. The inode and size tell them apart, or the
    revoked token would go on working."""
    path = tmp_path / "tokens.json"
    gateway = TokenStore(path)
    token = TokenStore(path).issue("a")
    assert gateway.verify(token).name == "a"
    tick = path.stat().st_mtime_ns
    assert TokenStore(path).revoke("a")
    os.utime(path, ns=(tick, tick))  # the rewrite, landed in the same tick
    assert gateway.verify(token) is None


def test_one_revocation_leaves_the_others(tmp_path):
    store = TokenStore(tmp_path / "tokens.json")
    a, b = store.issue("a"), store.issue("b")
    store.revoke("a")
    assert store.verify(a) is None and store.verify(b).name == "b"


def test_names_are_unique_and_required(tmp_path):
    store = TokenStore(tmp_path / "tokens.json")
    store.issue("a")
    for bad in ("a", " "):
        try:
            store.issue(bad)
        except ValueError:
            continue
        raise AssertionError(f"issued a duplicate or blank name: {bad!r}")


def test_the_old_single_key_is_adopted_once(tmp_path):
    store = TokenStore(tmp_path / "tokens.json")
    store.adopt("legacy", "omnia-old")
    store.adopt("legacy", "omnia-old")
    assert store.verify("omnia-old").name == "legacy"
    assert [n["name"] for n in store.names()] == ["legacy"]


def test_a_wrong_token_or_a_prefix_of_one_is_refused(tmp_path):
    store = TokenStore(tmp_path / "tokens.json")
    token = store.issue("laptop")

    assert store.verify(token[:-1] + ("a" if token[-1] != "a" else "b")) is None
    assert store.verify(token[:8]) is None


@pytest.mark.parametrize("issued", [False, True])
def test_presenting_nothing_is_never_a_match(tmp_path, issued):
    """Also with no tokens issued at all: a gateway with an empty store must not then accept
    every request that simply sends no key."""
    store = TokenStore(tmp_path / "tokens.json")
    if issued:
        store.issue("laptop")

    assert store.verify("") is None


class TestTheAdminScope:
    def test_an_admin_token_says_so_and_a_plain_one_does_not(self, tmp_path):
        store = TokenStore(tmp_path / "tokens.json")
        admin, plain = store.issue("owner", admin=True), store.issue("friend")
        assert store.verify(admin).admin
        assert not store.verify(plain).admin
        assert {r["name"]: r["scopes"] for r in store.names()} == {"owner": ["admin"],
                                                                   "friend": []}

    def test_a_0_3_entry_without_scopes_is_use_only(self, tmp_path):
        path = tmp_path / "tokens.json"
        token = TokenStore(path).issue("omnia")
        data = json.loads(path.read_text())
        assert "scopes" not in data["tokens"][0]
        holder = TokenStore(path).verify(token)
        assert holder.name == "omnia" and not holder.admin

    def test_adopting_the_same_token_with_admin_upgrades_it(self, tmp_path):
        store = TokenStore(tmp_path / "tokens.json")
        store.adopt("omnia", "omnia-" + "k" * 40)
        store.adopt("omnia", "omnia-" + "k" * 40, admin=True)
        assert store.verify("omnia-" + "k" * 40).admin
        # Never downgraded by adopting again without it.
        store.adopt("omnia", "omnia-" + "k" * 40)
        assert store.verify("omnia-" + "k" * 40).admin
        assert len(store.names()) == 1

    def test_another_token_under_the_same_name_is_refused(self, tmp_path):
        store = TokenStore(tmp_path / "tokens.json")
        store.adopt("omnia", "omnia-" + "k" * 40)
        with pytest.raises(ValueError, match="revoke it first"):
            store.adopt("omnia", "omnia-" + "j" * 40, admin=True)
        with pytest.raises(ValueError, match="already adopted as 'omnia'"):
            store.adopt("other", "omnia-" + "k" * 40)
        assert store.verify("omnia-" + "j" * 40) is None


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


def test_rotating_keeps_the_old_token_for_its_grace_then_only_the_new(tmp_path):
    clock = Clock()
    store = TokenStore(tmp_path / "node_tokens.json", clock=clock)
    old = store.issue("gpu-b")
    new = store.rotate("gpu-b", grace_seconds=600)
    assert new != old and store.verify(new).name == "gpu-b"
    clock.now += 599
    assert store.verify(old).name == "gpu-b"
    clock.now += 2
    assert store.verify(old) is None and store.verify(new).name == "gpu-b"


def test_a_rotated_token_keeps_its_scopes_and_a_revoke_ends_both(tmp_path):
    store = TokenStore(tmp_path / "tokens.json", clock=Clock())
    old = store.issue("ops", admin=True)
    new = store.rotate("ops", grace_seconds=60)
    assert store.verify(new).admin and store.verify(old).admin
    assert store.revoke("ops")
    assert store.verify(new) is None and store.verify(old) is None


def test_rotating_an_unknown_name_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no token called"):
        TokenStore(tmp_path / "tokens.json").rotate("nobody", grace_seconds=0)


def test_the_nodes_store_is_its_own(tmp_path):
    from omnia_infer.core.home import HomeLayout

    home = HomeLayout(tmp_path)
    node_token = TokenStore(home.node_tokens_file).issue("gpu-b")
    assert TokenStore(home.tokens_file).verify(node_token) is None
    assert home.node_tokens_file != home.tokens_file


def test_a_rotation_inside_the_last_ones_grace_is_refused_unless_it_has_none(tmp_path):
    clock = Clock()
    store = TokenStore(tmp_path / "node_tokens.json", clock=clock)
    first = store.issue("gpu-b")
    second = store.rotate("gpu-b", grace_seconds=600)
    clock.now += 60
    with pytest.raises(ValueError, match="rotated less than its grace ago"):
        store.rotate("gpu-b", grace_seconds=600)
    assert store.verify(first).name == "gpu-b", "the first token keeps its grace"
    third = store.rotate("gpu-b", grace_seconds=0)
    assert store.verify(third).name == "gpu-b" and store.verify(first) is None
    assert store.verify(second) is None
    clock.now += 600
    assert store.rotate("gpu-b", grace_seconds=600)


class TestFinerScopes:
    """D22: ``use`` and ``admin`` grant exactly their 0.15 rights (``use`` also reads pages, a
    kind 1.6 added); a permission's own name grants itself; a token's tenant is its ``tenant``
    field, else its name."""

    def test_use_and_admin_keep_their_rights(self):
        assert GRANTS["use"] == {Permission.INFER_TEXT, Permission.INFER_AUDIO,
                                 Permission.INFER_IMAGE, Permission.INFER_EMBEDDINGS,
                                 Permission.INFER_OCR, Permission.MODELS_READ,
                                 Permission.MODELS_OPERATE}
        assert GRANTS["admin"] == set(Permission)
        assert all(GRANTS[p.value] == {p} for p in Permission)

    def test_an_old_file_gives_the_same_permissions(self, tmp_path):
        path = tmp_path / "tokens.json"
        store = TokenStore(path)
        use, admin = store.issue("u"), store.issue("a", admin=True)
        assert json.loads(path.read_text())["tokens"][1]["scopes"] == ["admin"]
        assert {p for p in Permission if store.verify(use).permits(p)} == GRANTS["use"]
        assert {p for p in Permission if store.verify(admin).permits(p)} == set(Permission)

    def test_issue_without_the_new_flags_writes_the_same_keys(self, tmp_path):
        path = tmp_path / "tokens.json"
        TokenStore(path).issue("u")
        TokenStore(path).issue("a", admin=True)
        entries = json.loads(path.read_text())["tokens"]
        assert [sorted(e) for e in entries] == [["created", "name", "sha256"],
                                                ["created", "name", "scopes", "sha256"]]

    def test_a_fine_scoped_token_has_only_its_permissions(self, tmp_path):
        store = TokenStore(tmp_path / "tokens.json")
        token = store.issue("tts", scopes=["infer.audio", "models.read"], tenant="team-a")
        holder = store.verify(token)
        assert holder.permits(Permission.INFER_AUDIO) and holder.permits(Permission.MODELS_READ)
        assert not holder.permits(Permission.INFER_TEXT) and not holder.admin
        assert holder.tenant == "team-a"
        assert store.names()[0]["tenant"] == "team-a"
        assert store.verify(store.issue("solo")).tenant == "solo"
        assert "tenant" not in store.names()[1]

    def test_an_unknown_scope_or_a_bad_tenant_is_refused(self, tmp_path):
        store = TokenStore(tmp_path / "tokens.json")
        with pytest.raises(ValueError, match="unknown scope"):
            store.issue("x", scopes=["infer.everything"])
        with pytest.raises(ValueError, match="a tenant is"):
            store.issue("x", tenant="a b")
        assert store.names() == []

    def test_an_unknown_scope_in_the_file_grants_nothing(self, tmp_path):
        path = tmp_path / "tokens.json"
        store = TokenStore(path)
        token = store.issue("x")
        data = json.loads(path.read_text())
        data["tokens"][0]["scopes"] = ["from.the.future"]
        path.write_text(json.dumps(data))
        holder = TokenStore(path).verify(token)
        assert not any(holder.permits(p) for p in Permission)

    def test_set_changes_scopes_and_tenant_and_can_put_them_back(self, tmp_path):
        path = tmp_path / "tokens.json"
        store = TokenStore(path)
        token = store.issue("app")
        gateway = TokenStore(path)
        store.set("app", scopes=["infer.text"], tenant="team-b")
        holder = gateway.verify(token)
        assert holder.scopes == {"infer.text"} and holder.tenant == "team-b"
        store.set("app", tenant="")
        assert gateway.verify(token).tenant == "app"
        store.set("app", scopes=[])
        assert sorted(json.loads(path.read_text())["tokens"][0]) == ["created", "name",
                                                                       "sha256"]
        with pytest.raises(ValueError, match="no token called"):
            store.set("nobody", tenant="x")

    def test_adopting_again_adds_scopes_and_sets_the_tenant(self, tmp_path):
        store = TokenStore(tmp_path / "tokens.json")
        token = "omnia-" + "k" * 40
        store.adopt("omnia", token)
        store.adopt("omnia", token, scopes=["models.manage"], tenant="desk")
        holder = store.verify(token)
        assert holder.permits(Permission.MODELS_MANAGE) and holder.tenant == "desk"


def test_adopting_with_a_permission_keeps_the_implicit_use(tmp_path):
    """An entry with no scopes is ``use``; adding a permission keeps it (CodeRabbit, #58)."""
    store = TokenStore(tmp_path / "tokens.json")
    token = "omnia-" + "k" * 40
    store.adopt("omnia", token)
    store.adopt("omnia", token, scopes=["models.manage"])
    holder = store.verify(token)
    assert holder.permits(Permission.INFER_TEXT) and holder.permits(Permission.MODELS_MANAGE)
    assert holder.scopes == {"models.manage", "use"}
