"""One deployment's home folder and its ``config.toml`` (§2.9).

    resolver.py     HomeResolver, resolve_home, ROOT, HOME_ENV, INSTALLED_HOME: where the home is
    layout.py       HomeLayout: config.toml, engines/, models/, bin/, runtime/, state/
    models_dir.py   ModelsDirResolver, MODELS_DIR_ENV: where the weights live (--models-dir,
                    OMNIA_INFER_MODELS_DIR, [paths] models, <home>/models)
    lock.py         HomeLock, HomeInUse: one gateway per home (an OS lock on state/gateway.lock)
    tables/         TomlTable, DevicesStore, QueueStore, LoggingStore, ContextStore (+
                    ContextSettings), ReplicaStore, RoutingStore (+ RoutingSettings), NodesStore (+
                    NodeSettings), GatewayStore (+ GatewaySettings): one [table] of config.toml
                    each; MAX_GPUS_ENV, MAX_OFFLOAD_ENV, CTX_SIZE_ENV, LOG_FORMAT_ENV,
                    KV_CACHE_TYPES, SATURATION_MODES
    hand_models.py  ModelSpec, CpuBusyOverride, KINDS, SectionReader: the hand [[models]] table
    tenants.py      TenantStore, TenancySettings, TenantPolicy, PRIORITIES: [tenants] and
                    [tenants."<name>"], who shares the server and on what terms
    tokens.py       The access keys: who has one, and what it allows.
"""

from omnia_infer.core.home.layout import HomeLayout
from omnia_infer.core.home.lock import HomeInUse, HomeLock
from omnia_infer.core.home.models_dir import MODELS_DIR_ENV, ModelsDirResolver
from omnia_infer.core.home.resolver import (
           HOME_ENV,
           INSTALLED_HOME,
           ROOT,
           HomeResolver,
           resolve_home,
)
from omnia_infer.core.home.tables import (
           CTX_SIZE_ENV,
           KV_CACHE_TYPES,
           LOG_FORMAT_ENV,
           MAX_GPUS_ENV,
           MAX_OFFLOAD_ENV,
           SATURATION_MODES,
           ContextSettings,
           ContextStore,
           DevicesStore,
           GatewaySettings,
           GatewayStore,
           LoggingStore,
           NodeSettings,
           NodesStore,
           QueueStore,
           ReplicaStore,
           RoutingSettings,
           RoutingStore,
           TomlTable,
)
from omnia_infer.core.home.tables.models.hand_written import (
           KINDS,
           CpuBusyOverride,
           ModelSpec,
           SectionReader,
)
from omnia_infer.core.home.tables.tenants import (
           PRIORITIES,
           TenancySettings,
           TenantPolicy,
           TenantStore,
)

__all__ = ["CTX_SIZE_ENV", "HOME_ENV", "INSTALLED_HOME", "KINDS", "KV_CACHE_TYPES",
           "LOG_FORMAT_ENV", "MAX_GPUS_ENV", "MAX_OFFLOAD_ENV", "MODELS_DIR_ENV", "PRIORITIES",
           "ROOT", "SATURATION_MODES", "ContextSettings", "ContextStore", "CpuBusyOverride",
           "DevicesStore", "GatewaySettings", "GatewayStore", "HomeInUse", "HomeLayout",
           "HomeLock", "HomeResolver", "LoggingStore", "ModelSpec", "ModelsDirResolver",
           "NodeSettings", "NodesStore", "QueueStore", "ReplicaStore", "RoutingSettings",
           "RoutingStore", "SectionReader", "TenancySettings", "TenantPolicy", "TenantStore",
           "TomlTable", "resolve_home"]
