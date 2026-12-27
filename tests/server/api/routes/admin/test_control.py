"""``GET /admin/routes``: an admin token reads the route table (``omnia.routing.v1``'s
``RouteTableSnapshot``); a ``use`` token is refused (403)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from omnia_infer.server.api.app import ApiApp
from omnia_infer.server.bootstrap.container import Container


def test_admin_reads_the_route_table_and_use_is_refused(tmp_path):
    container = Container(tmp_path)
    use = container.tokens.issue("use")
    admin = container.tokens.issue("ops", admin=True)
    with TestClient(ApiApp(container).build()) as client:
        as_admin = client.get("/admin/routes", headers={"Authorization": f"Bearer {admin}"})
        as_use = client.get("/admin/routes", headers={"Authorization": f"Bearer {use}"})
    assert as_admin.status_code == 200
    assert as_admin.json()["epoch"] == container.model_manager.routes.epoch
    assert as_use.status_code == 403 and as_use.json()["error"]["code"] == "forbidden"


def test_the_gateway_recycle_is_admins_and_answers_202_409_or_501(tmp_path):
    """``POST /admin/gateway/recycle``: 202 once it begins, 409 ``busy`` while one runs (or
    the server stops), 501 ``not_configured`` with one process; a ``use`` token is refused."""
    container = Container(tmp_path)
    use = container.tokens.issue("use")
    admin = {"Authorization": f"Bearer {container.tokens.issue('ops', admin=True)}"}
    with TestClient(ApiApp(container).build()) as client:
        alone = client.post("/admin/gateway/recycle", headers=admin)
        assert alone.status_code == 501 and alone.json()["error"]["code"] == "not_configured"
        busy = [False]

        def recycler() -> int:
            if busy[0]:
                raise RuntimeError("busy")
            busy[0] = True
            return 3

        container.control_service.recycler = recycler
        begun = client.post("/admin/gateway/recycle", headers=admin)
        assert begun.status_code == 202 and begun.json() == {"recycling": 3}
        again = client.post("/admin/gateway/recycle", headers=admin)
        assert again.status_code == 409 and again.json()["error"]["code"] == "busy"
        refused = client.post("/admin/gateway/recycle",
                              headers={"Authorization": f"Bearer {use}"})
        assert refused.status_code == 403
