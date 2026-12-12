"""``[routing]`` and ``[routing."<model id>"]``: how requests are spread over a model's
replicas.

Holds: ``SATURATION_MODES``, ``RoutingSettings``, ``RoutingStore``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, ClassVar, Mapping

from omnia_infer.core.errors import ConfigError
from omnia_infer.core.home.tables.document import TomlTable, _whole

#: What a saturated pool does (``[routing] saturation``): nothing; count and log it; or refuse
#: the request with 429.
SATURATION_MODES = ("off", "shadow", "enforce")


@dataclasses.dataclass(frozen=True)
class RoutingSettings:
    """How requests are spread over one model's replicas (``[routing]``, then
    ``[routing."<id>"]``); every name is a registered router plugin."""

    #: Filters, run in order; each drops candidates the request should not go to.
    filters: tuple[str, ...] = ("free_slot", "balanced")
    #: (scorer name, weight >= 0), in the order written; unnamed or weight 0 = not run.
    scorers: tuple[tuple[str, float], ...] = (("prefix", 2.0), ("session", 1.0), ("load", 1.0))
    #: What chooses among the scored candidates.
    picker: str = "max_score"
    #: One of :data:`SATURATION_MODES`.
    saturation: str = "shadow"
    #: Requests waiting for a slot on EVERY replica at which the pool is saturated.
    saturation_waiting: int = 8
    #: ``kv_overlap``'s weight of the prefill a replica would save, in (0, 1]: at 1 a full
    #: hit is worth one request of load (D34).
    overlap_credit: float = 1.0


class RoutingStore:
    """``[routing]`` in ``config.toml``: its profile fields are every model's defaults; any other
    key names a model and is a table of the same fields, laid over them key by key (``scorers``
    replaced whole). Read again each time a model's pool is built."""

    KEYS: ClassVar[tuple[str, ...]] = ("filters", "scorers", "picker", "saturation",
                                       "saturation_waiting", "overlap_credit")

    def __init__(self, config_file: Path) -> None:
        self._table = TomlTable(config_file, "routing")

    def model_ids(self) -> list[str]:
        """The model ids the operator wrote a table for: the keys that are not profile
        fields."""
        return [key for key in self._table.read() if key not in self.KEYS]

    def settings(self, model_id: str) -> RoutingSettings:
        """``model_id``'s settings: the defaults, then ``[routing]``'s fields, then its own
        table's (none for "").

        Raises:
            ConfigError: an unknown key, a model entry that is not a table, ``filters`` not a
                list of strings, a weight that is not a number of 0 or more, ``picker`` not a
                name, ``saturation`` not one of :data:`SATURATION_MODES`, or
                ``saturation_waiting`` not a whole number of 1 or more, or
                ``overlap_credit`` not a number above 0 and at most 1.
        """
        table = self._table.read()
        fields = self._fields({k: v for k, v in table.items() if k in self.KEYS}, "[routing]")
        if model_id and model_id not in self.KEYS:
            raw = table.get(model_id, {})
            where = f'[routing."{model_id}"]'
            if not isinstance(raw, dict):
                raise ConfigError(f"{where} must be a table of {', '.join(self.KEYS)}, not "
                                  f"{raw!r} ([routing]'s own keys are {', '.join(self.KEYS)}; "
                                  "any other names a model)")
            unknown = set(raw) - set(self.KEYS)
            if unknown:
                raise ConfigError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}; "
                                  f"known: {', '.join(self.KEYS)}")
            fields.update(self._fields(raw, where))
        return RoutingSettings(**fields)

    def check(self) -> None:
        """``[routing]`` and every model's table, read once.

        Raises:
            ConfigError: as :meth:`settings`, for the first that is wrong.
        """
        self.settings("")
        for model_id in self.model_ids():
            self.settings(model_id)

    @staticmethod
    def _fields(raw: Mapping[str, Any], where: str) -> dict[str, Any]:
        """``raw``'s profile fields, checked, as :class:`RoutingSettings` arguments."""
        fields: dict[str, Any] = {}
        if "filters" in raw:
            filters = raw["filters"]
            if not isinstance(filters, list) or not all(isinstance(f, str) for f in filters):
                raise ConfigError(f"{where} filters must be a list of names, not {filters!r}")
            fields["filters"] = tuple(filters)
        if "scorers" in raw:
            scorers = raw["scorers"]
            if not isinstance(scorers, dict):
                raise ConfigError(f"{where} scorers must be a table of name = weight, not "
                                  f"{scorers!r}")
            for name, weight in scorers.items():
                if isinstance(weight, bool) or not isinstance(weight, (int, float)) \
                        or not weight >= 0:
                    raise ConfigError(f"{where} scorers.{name} must be a number of 0 or more, "
                                      f"not {weight!r}")
            fields["scorers"] = tuple((name, float(w)) for name, w in scorers.items())
        if "picker" in raw:
            picker = raw["picker"]
            if not isinstance(picker, str) or not picker:
                raise ConfigError(f"{where} picker must be a name, not {picker!r}")
            fields["picker"] = picker
        if "saturation" in raw:
            saturation = raw["saturation"]
            if saturation not in SATURATION_MODES:
                raise ConfigError(f"{where} saturation must be one of "
                                  f"{', '.join(SATURATION_MODES)}, not {saturation!r}")
            fields["saturation"] = saturation
        if "saturation_waiting" in raw:
            fields["saturation_waiting"] = _whole(raw["saturation_waiting"],
                                                  f"{where} saturation_waiting")
        if "overlap_credit" in raw:
            credit = raw["overlap_credit"]
            if isinstance(credit, bool) or not isinstance(credit, (int, float)) \
                    or not 0 < credit <= 1:
                raise ConfigError(f"{where} overlap_credit must be a number above 0 and at "
                                  f"most 1, not {credit!r}")
            fields["overlap_credit"] = float(credit)
        return fields
