"""Small, inert dependency bundles for :class:`~omnia_infer.services.admin.library_service.
ModelLibraryService`'s constructor: no behaviour of their own, just names for its two natural
groups of collaborators."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from omnia_infer.inference.catalog import ModelCatalog
    from omnia_infer.inference.catalog.offer import AvailabilityResolver, ModelFilter, ModelOffer
    from omnia_infer.inference.install import EngineInstaller, ModelInstaller
    from omnia_infer.inference.install.state import InstallRecord


@dataclasses.dataclass(frozen=True)
class CatalogLookup:
    """What a model is, whether it is offered, and how a ``(model, mode)`` resolves."""

    catalog: "ModelCatalog"
    model_offer: "ModelOffer"
    availability: "AvailabilityResolver"
    model_filter: Optional["ModelFilter"] = None


@dataclasses.dataclass(frozen=True)
class EngineInstallation:
    """What installs an engine's env (``prepare``) or a model's weights (``fetch``), and the
    version an install is recorded against."""

    engine_installer: "EngineInstaller"
    install_record: "InstallRecord"
    model_installer: "ModelInstaller"
    server_version: str
