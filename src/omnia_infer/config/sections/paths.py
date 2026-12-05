"""``[paths]``: the folders a deployment owns, and the files and caches inside them."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from omnia_infer.config.home import ROOT


@dataclasses.dataclass(frozen=True)
class PathsConfig:
    #: What this deployment owns at runtime: tokens, the legacy key, logs.
    state: Path = ROOT / "state"
    #: Downloaded model weights. Inside the repository, so everything the server fetched sits
    #: in one folder that can be measured, moved or deleted, rather than in a home-wide cache.
    model_cache: Path = ROOT / ".model-cache"

    @classmethod
    def under(cls, home: Path) -> "PathsConfig":
        """The default layout inside ``home``: ``state/`` and ``.model-cache/``."""
        return cls(state=home / "state", model_cache=home / ".model-cache")

    @property
    def tokens_file(self) -> Path:
        return self.state / "tokens.json"

    @property
    def settings_file(self) -> Path:
        return self.state / "settings.json"

    @property
    def legacy_key_file(self) -> Path:
        return self.state / "api-key.txt"

    @property
    def logs(self) -> Path:
        return self.state / "logs"

    @property
    def hf_hub_cache(self) -> Path:
        """Hugging Face downloads (vLLM, MLX, diffusers): the hub that HF_HOME set to
        <model_cache>/huggingface used to fill, so nothing downloaded before is fetched again."""
        return self.model_cache / "huggingface" / "hub"

    @property
    def vllm_cache(self) -> Path:
        """vLLM's own cache: its compiled graphs, kept with the weights."""
        return self.model_cache / "vllm"

    @property
    def llama_cache(self) -> Path:
        """llama.cpp's own downloads (``-hf``)."""
        return self.model_cache / "llama.cpp"
