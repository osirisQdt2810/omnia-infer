"""``GET /admin/nodes``: an admin token sees the cluster's nodes (none on a server without
``[nodes]``); a ``use`` token is refused (403)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from omnia_infer.server.api.app import ApiApp
from omnia_infer.server.bootstrap.container import Container


def test_admin_sees_the_nodes_and_use_is_refused(tmp_path):
    container = Container(tmp_path)
    use = container.tokens.issue("use")
    admin = container.tokens.issue("ops", admin=True)
    with TestClient(ApiApp(container).build()) as client:
        as_admin = client.get("/admin/nodes", headers={"Authorization": f"Bearer {admin}"})
        as_use = client.get("/admin/nodes", headers={"Authorization": f"Bearer {use}"})
    assert (as_admin.status_code, as_admin.json()) == (200, [])
    assert as_use.status_code == 403 and as_use.json()["error"]["code"] == "forbidden"
