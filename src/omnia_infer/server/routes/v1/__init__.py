"""``/v1``: the OpenAI-compatible routes, and passing a request on to its model.

    openai_routes.py    OpenAIRoutes: the ``/v1`` catch-all and the model listing
    v1_endpoints.py     V1Endpoints: the kind of model each first segment is for
    requested_model.py  RequestedModel: the ``model`` a JSON body or a form names
    engine_proxy.py     EngineProxy: the request to the engine, the reply (or stream) back
"""

from omnia_infer.server.routes.v1.engine_proxy import EngineProxy
from omnia_infer.server.routes.v1.openai_routes import OpenAIRoutes
from omnia_infer.server.routes.v1.requested_model import RequestedModel
from omnia_infer.server.routes.v1.v1_endpoints import V1Endpoint, V1Endpoints

__all__ = ["EngineProxy", "OpenAIRoutes", "RequestedModel", "V1Endpoint", "V1Endpoints"]
