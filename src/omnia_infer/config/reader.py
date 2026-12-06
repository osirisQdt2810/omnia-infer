"""Reading each table of a config file into its section, every key and value checked.

Unknown keys are errors — a typo that silently falls back to a default is a model that quietly
never runs.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any, Optional

from omnia_infer.config.errors import ConfigError
from omnia_infer.config.sections import (
    KINDS,
    MODES,
    CpuBusyOverride,
    DevicesConfig,
    ManagedConfig,
    ModelChoice,
    ModelSpec,
    PathsConfig,
    ServerConfig,
)

#: 0.4's ``[managed]`` keys for its one-mode selection, read as a fallback.
_LEGACY_MANAGED = ("mode", "text", "stt")
#: A model's id names its log file, so it is held to what is safe in one.
_MODEL_ID = r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}"


class SectionReader:
    """Turns the raw tables of a parsed TOML file into checked section objects."""

    def server(self, raw: dict[str, Any]) -> ServerConfig:
        server = self._build(ServerConfig, raw, "server")
        self._check_whole(server.port, "[server]", "port", 1, 65535)
        for name in ("idle_timeout_minutes", "reaper_interval_seconds", "cpu_busy_load"):
            self._check_positive(getattr(server, name), "[server]", name)
        return server

    def paths(self, raw: dict[str, Any], home: Path) -> PathsConfig:
        """``[paths]``, its relative folders resolved against ``home``."""
        default = PathsConfig.under(home)
        paths_raw = {"state": default.state, "model_cache": default.model_cache, **raw}
        for key in ("state", "model_cache"):
            value = Path(paths_raw[key]).expanduser()
            paths_raw[key] = value if value.is_absolute() else home / value
        return self._build(PathsConfig, paths_raw, "paths")

    def devices(self, raw: dict[str, Any]) -> DevicesConfig:
        devices = self._build(DevicesConfig, raw, "devices")
        for name in ("single_device", "exclusive"):
            if not isinstance(getattr(devices, name), bool):
                raise ConfigError(f"[devices]: {name} must be true or false, "
                                  f"not {getattr(devices, name)!r}")
        return devices

    def model(self, raw: dict[str, Any], index: int) -> ModelSpec:
        where = f"[[models]] #{index + 1}"
        for key in ("id", "kind", "engine"):
            if key not in raw:
                raise ConfigError(f"{where}: missing {key!r}")
        model_id = raw["id"]
        if not isinstance(model_id, str) or not re.fullmatch(_MODEL_ID, model_id):
            # Accepted, "Qwen/Qwen2.5-1.5B" loads, and then every start fails to open its log.
            raise ConfigError(f"{where}: id {model_id!r} must be 1 to 64 letters, digits, '.', "
                              "'_' or '-', starting with a letter or digit: it names the model's "
                              "log file")
        if raw["kind"] not in KINDS:
            raise ConfigError(f"{where}: kind must be one of {KINDS}, not {raw['kind']!r}")
        # 0.6 never reads this back (WorkerPool always picks its own free port): checked only
        # when an old config still names one, so a real typo there is still caught.
        if "port" in raw:
            self._check_whole(raw["port"], where, "port", 1, 65535)
        # Compared with each device's free memory at every start: a string there fails them all.
        self._check_whole(raw.get("required_mib", 0), where, "required_mib", 0)
        if "when_cpu_busy" in raw:
            raw = {**raw, "when_cpu_busy": self._cpu_busy_override(raw["when_cpu_busy"], where)}
        if not isinstance(raw.get("probe", ""), str):
            raise ConfigError(f"{where}: probe must be a device probe's name, not "
                              f"{raw['probe']!r}")
        spec = self._build(ModelSpec, raw, where)
        return dataclasses.replace(spec, options=dict(spec.options))

    def managed(self, raw: Any) -> ManagedConfig:
        """The ``[managed]`` table, every key checked: it is written by ``init``, so anything
        else in it is a hand edit gone wrong."""
        if not isinstance(raw, dict):
            raise ConfigError(f"[managed]: must be a table, not {raw!r}")
        rest = {key: value for key, value in raw.items()
                if key not in ("selection", *_LEGACY_MANAGED)}
        managed = self._build(ManagedConfig, rest, "managed")
        if not isinstance(managed.shared, bool):
            raise ConfigError(f"[managed]: shared must be true or false, not {managed.shared!r}")
        if not isinstance(managed.llamacpp_binary, str):
            raise ConfigError("[managed]: llamacpp_binary must be the path to a llama-server, "
                              f"not {managed.llamacpp_binary!r}")
        if "selection" in raw:
            if set(raw) & set(_LEGACY_MANAGED):
                raise ConfigError("[managed]: mode, text and stt are 0.4's selection; with "
                                  "[managed.selection] they must go")
            text, stt = self._selection(raw["selection"])
        else:
            text, stt = self._legacy_selection(raw)
        return dataclasses.replace(managed, text=text, stt=stt)

    def _selection(self, raw: Any) -> tuple[Optional[ModelChoice], tuple[ModelChoice, ...]]:
        """``[managed.selection]``: the text model and the speech models, each with its mode."""
        where = "[managed.selection]"
        if not isinstance(raw, dict) or set(raw) - {"text", "stt"}:
            raise ConfigError(f"{where}: must be a table of text and stt, not {raw!r}")
        text = self._choice(raw["text"], f"{where} text") if "text" in raw else None
        stt = raw.get("stt", [])
        if not isinstance(stt, list):
            raise ConfigError(f"{where}: stt must be a list of {{model, mode}}, not {stt!r}")
        choices = tuple(self._choice(item, f"{where} stt") for item in stt)
        models = [choice.model for choice in choices]
        if len(set(models)) != len(models):
            raise ConfigError(f"{where}: a speech model is chosen twice in {models!r}")
        return text, choices

    @staticmethod
    def _choice(raw: Any, where: str) -> ModelChoice:
        if not isinstance(raw, dict) or set(raw) != {"model", "mode"}:
            raise ConfigError(f"{where}: must be {{model = \"<id>\", mode = \"cpu\"|\"gpu\"}}, "
                              f"not {raw!r}")
        if not isinstance(raw["model"], str) or not raw["model"]:
            raise ConfigError(f"{where}: model must be a model id, not {raw['model']!r}")
        if raw["mode"] not in MODES:
            raise ConfigError(f"{where}: mode must be one of {MODES}, not {raw['mode']!r}")
        return ModelChoice(raw["model"], raw["mode"])

    @staticmethod
    def _legacy_selection(raw: dict[str, Any]) -> tuple[Optional[ModelChoice],
                                                        tuple[ModelChoice, ...]]:
        """0.4's ``mode``, ``text`` and ``stt``: every model in that one mode."""
        mode, text, stt = raw.get("mode", ""), raw.get("text", ""), raw.get("stt", [])
        if mode not in MODES:
            raise ConfigError(f"[managed]: mode must be one of {MODES}, not {mode!r}")
        if not isinstance(text, str):
            raise ConfigError(f"[managed]: text must be a model id or \"\", not {text!r}")
        if not isinstance(stt, (list, tuple)) or not all(isinstance(i, str) and i for i in stt):
            raise ConfigError(f"[managed]: stt must be a list of model ids, not {stt!r}")
        return (ModelChoice(text, mode) if text else None,
                tuple(ModelChoice(model, mode) for model in dict.fromkeys(stt)))

    def _cpu_busy_override(self, raw: Any, where: str) -> CpuBusyOverride:
        """A ``[models.when_cpu_busy]`` table. Its options are checked by the model's engine, as
        the model's own are."""
        where = f"{where} when_cpu_busy"
        if not isinstance(raw, dict):
            raise ConfigError(f"{where}: must be a table, not {raw!r}")
        override = self._build(CpuBusyOverride, raw, where)
        if override.required_mib is not None:
            self._check_whole(override.required_mib, where, "required_mib", 0)
        if not isinstance(override.options, dict):
            raise ConfigError(f"{where}: options must be a table, not {override.options!r}")
        return dataclasses.replace(override, options=dict(override.options))

    @staticmethod
    def _build(cls: type, raw: dict[str, Any], where: str):
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ConfigError(f"[{where}]: unknown key(s): {', '.join(sorted(unknown))}")
        return cls(**raw)

    @staticmethod
    def _check_whole(value: Any, where: str, name: str, low: int,
                     high: Optional[int] = None) -> None:
        # A bool is an int to Python, and `port = true` is not a port.
        if (isinstance(value, bool) or not isinstance(value, int) or value < low
                or (high is not None and value > high)):
            span = f"from {low} to {high}" if high is not None else f"of {low} or more"
            raise ConfigError(f"{where}: {name} must be a whole number {span}, not {value!r}")

    @staticmethod
    def _check_positive(value: Any, where: str, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
            raise ConfigError(f"{where}: {name} must be a number above 0, not {value!r}")
