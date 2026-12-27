"""The home's ``config.toml`` tables, each read and written whole.

    document.py     TomlTable: read/replace ONE top-level ``[name]`` table (with ``subtables``,
                    the whole ``[name."<key>"]`` family), every other section untouched — the
                    one hand-rolled TOML writer every store here shares; MAX_GPUS_ENV,
                    MAX_OFFLOAD_ENV, CTX_SIZE_ENV, LOG_FORMAT_ENV, KV_CACHE_TYPES, LOG_FORMATS
    devices.py      DevicesStore (``[devices]``: ``operator_binaries``, ``exclusive``,
                    ``max_gpus``, ``max_offload`` and the probe settings, §2.4), QueueStore
                    (``[queue]``: ``load_wait_seconds``), LoggingStore (``[logging]``:
                    ``format``, ``text`` or ``json``, ``OMNIA_INFER_LOG_FORMAT`` ahead of it,
                    read by ``serve`` alone)
    models.py       ContextStore (``[context."<model id>"]``: a text model's ``ctx_size``,
                    ``parallel`` and ``kv_cache_type``, ``ContextSettings``; ``ctx_size``
                    defaulting to ``OMNIA_INFER_CTX_SIZE``), ReplicaStore
                    (``[replicas."<model id>"]``: ``max``, how many replicas of one model may
                    run at once, 1 unless set)
    routing.py      RoutingStore: ``[routing]`` and ``[routing."<model id>"]``, how requests are
                    spread over a model's replicas (``RoutingSettings``: ``filters``,
                    ``scorers``, ``picker``, ``saturation``, ``saturation_waiting``); read only
                    where ``max`` is above 1; SATURATION_MODES
    cluster.py      NodesStore (``[nodes]``: where other machines' agents dial, its TLS, and
                    their lease, ``NodeSettings``; absent, the gateway has no remote nodes),
                    GatewayStore (``[gateway]``: ``workers``, the gateway worker processes,
                    ``GatewaySettings``; 1, this one process, unless set; ``serve --workers``
                    wins; ``worker``, ``python`` or the native ``go``, 1.1)

A ``[selection]`` table a 0.7 home still has is never read (0.8 serves every installed model).
"""

from omnia_infer.core.home.tables.cluster import (
    GatewaySettings,
    GatewayStore,
    NodeSettings,
    NodesStore,
)
from omnia_infer.core.home.tables.devices import DevicesStore, LoggingStore, QueueStore
from omnia_infer.core.home.tables.document import (
    CTX_SIZE_ENV,
    KV_CACHE_TYPES,
    LOG_FORMAT_ENV,
    LOG_FORMATS,
    MAX_GPUS_ENV,
    MAX_OFFLOAD_ENV,
    TomlTable,
)
from omnia_infer.core.home.tables.models.limits import ContextSettings, ContextStore, ReplicaStore
from omnia_infer.core.home.tables.routing import (
    SATURATION_MODES,
    RoutingSettings,
    RoutingStore,
)

__all__ = ["CTX_SIZE_ENV", "KV_CACHE_TYPES", "LOG_FORMATS", "LOG_FORMAT_ENV", "MAX_GPUS_ENV",
           "MAX_OFFLOAD_ENV", "SATURATION_MODES", "ContextSettings", "ContextStore",
           "DevicesStore", "GatewaySettings", "GatewayStore", "LoggingStore", "NodeSettings",
           "NodesStore", "QueueStore", "ReplicaStore", "RoutingSettings", "RoutingStore",
           "TomlTable"]
