"""``TenantsRouter``: ``/admin/tenants`` (``cluster.admin``; not in the client): who shares the
server, on what terms, what each has left now and used per UTC day; a tenant's own terms put or
dropped live. 501 ``not_configured`` while tenancy is off."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Body

if TYPE_CHECKING:
    from omnia_infer.coordinator.admin.tenants.service import TenantService


class TenantsRouter:
    def __init__(self, tenants: "TenantService") -> None:
        self.tenants = tenants

    def router(self) -> APIRouter:
        router = APIRouter()
        router.add_api_route("/admin/tenants", self.list_tenants, methods=["GET"],
                             response_model=list[dict], summary="Every tenant (admin)")
        router.add_api_route("/admin/tenants/{name}", self.one_tenant, methods=["GET"],
                             response_model=dict, summary="One tenant (admin)")
        router.add_api_route("/admin/tenants/{name}", self.put_tenant, methods=["PUT"],
                             response_model=dict, summary="Set a tenant's own terms (admin)")
        router.add_api_route("/admin/tenants/{name}", self.delete_tenant, methods=["DELETE"],
                             response_model=dict, summary="Drop a tenant's own terms (admin)")
        return router

    async def list_tenants(self) -> list[dict]:
        """Each tenant: its terms, its tokens, what it has left now, its usage per UTC day."""
        return self.tenants.list()

    async def one_tenant(self, name: str) -> dict:
        return self.tenants.get(name)

    async def put_tenant(self, name: str, fields: Annotated[dict, Body()]) -> dict:
        """Its own ``[tenants."<name>"]`` table, replaced by ``fields`` (weight, priority,
        requests_per_minute, tokens_per_minute, tokens_per_day, concurrent, models): written
        to config.toml (the ``[tenants]`` tables are rewritten, comments in them dropped) and
        in force at once."""
        return self.tenants.put(name, fields)

    async def delete_tenant(self, name: str) -> dict:
        """Its own table dropped: it has the defaults again, at once."""
        return self.tenants.delete(name)
