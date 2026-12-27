"""``/admin/tenants``: an admin token sees and changes the tenants; a ``use`` token is refused
(403); with tenancy off it answers 501 ``not_configured``."""

from __future__ import annotations

from fastapi.testclient import TestClient

from omnia_infer.server.api.app import ApiApp
from omnia_infer.server.bootstrap.container import Container


def _client(tmp_path, config: str):
    (tmp_path / "config.toml").write_text(config, encoding="utf-8")
    container = Container(tmp_path)
    admin = {"Authorization": f"Bearer {container.tokens.issue('ops', admin=True)}"}
    use = {"Authorization": f"Bearer {container.tokens.issue('app', tenant='team-a')}"}
    return TestClient(ApiApp(container).build()), admin, use


def test_admin_sees_and_changes_them_and_use_is_refused(tmp_path):
    client, admin, use = _client(tmp_path, '[tenants]\n\n[tenants."team-a"]\nweight = 2\n')
    with client:
        listed = client.get("/admin/tenants", headers=admin)
        assert listed.status_code == 200
        assert [t["name"] for t in listed.json()] == ["ops", "team-a"]
        assert client.get("/admin/tenants/team-a", headers=admin).json()["tokens"] == ["app"]
        put = client.put("/admin/tenants/team-b", headers=admin, json={"concurrent": 1})
        assert put.status_code == 200 and put.json()["policy"]["concurrent"] == 1
        bad = client.put("/admin/tenants/team-b", headers=admin, json={"weight": -1})
        assert bad.status_code == 400 and bad.json()["error"]["code"] == "bad_request"
        assert client.delete("/admin/tenants/team-b", headers=admin).status_code == 200
        assert client.get("/admin/tenants/nobody", headers=admin).status_code == 404
        refused = client.get("/admin/tenants", headers=use)
        assert refused.status_code == 403 and refused.json()["error"]["code"] == "forbidden"
        assert client.put("/admin/tenants/x", headers=use, json={}).status_code == 403


def test_off_it_is_501_not_configured(tmp_path):
    client, admin, _use = _client(tmp_path, "")
    with client:
        for method, path in (("GET", "/admin/tenants"), ("GET", "/admin/tenants/a"),
                             ("DELETE", "/admin/tenants/a")):
            answer = client.request(method, path, headers=admin)
            assert answer.status_code == 501
            assert answer.json()["error"]["code"] == "not_configured"
        assert client.put("/admin/tenants/a", headers=admin, json={}).status_code == 501
