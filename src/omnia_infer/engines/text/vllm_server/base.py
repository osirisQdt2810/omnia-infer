"""``VllmServerEngine``: what an engine extends that starts vLLM's own server.

It batches continuously: ``--max-num-seqs`` is always passed (``parallel``, else the one in its
arguments, else the engine's own :attr:`~VllmServerEngine.default_max_num_seqs`), so the gateway
admits exactly what the engine batches. ``ctx_size`` is ``--max-model-len``: each request's window,
since vLLM pages its cache and holds no request to a share.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from omnia_infer.core.contracts.engine.gauges import EngineGauges
from omnia_infer.engines.base import Batching
from omnia_infer.engines.text.base import TextEngine
from omnia_infer.engines.text.vllm_server.options import VllmServerOptions

if TYPE_CHECKING:
    from omnia_infer.engines.launch import EngineEnv, ServedModel


class VllmServerEngine(TextEngine):
    """vLLM's own server: its command, how many requests it batches, where it says its load."""

    Options: ClassVar[type] = VllmServerOptions
    batching: ClassVar[Batching] = Batching.CONTINUOUS
    #: Its Prometheus gauges; KV usage under V1's name, else V0's.
    gauges: ClassVar[EngineGauges] = EngineGauges.prometheus(
        running=("vllm:num_requests_running",), waiting=("vllm:num_requests_waiting",),
        kv_usage=("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"))
    #: ``--max-num-seqs`` when neither ``parallel`` nor its arguments say.
    default_max_num_seqs: ClassVar[int]

    def command(self, model: "ServedModel", env: "EngineEnv", port: int,
                *flags: str) -> tuple[str, ...]:
        """``vllm serve``: what every such engine says, then its own ``flags``, then what the
        catalog and a person add."""
        options = self.check_options(model)
        # ``python -m``, never the ``vllm`` console script: pip writes that script's shebang
        # with the staging venv's path, which is gone once the env is renamed into place.
        return (str(env.python), "-m", "vllm.entrypoints.cli.main", "serve", options.model,
                "--host", "127.0.0.1", "--port", str(port), "--served-model-name", model.id,
                "--max-model-len", str(self.context_tokens(model)),
                "--max-num-seqs", str(self.sequence_limit(model)),
                *flags, *model.server_args, *options.extra_args)

    def hub_env(self, model: "ServedModel", env: "EngineEnv") -> dict[str, str]:
        """A catalog model's files are here. A repository a person wrote is fetched into whatever
        cache the server's own environment names, or none: that is theirs to say."""
        return env.hub(offline=True) if self.check_options(model).offline else {}

    def catalog_options(self, variant, mode, weights_dir) -> dict:
        return {"model": str(self.variant_folder(variant, weights_dir)), "offline": True}

    def context_tokens(self, model: "ServedModel") -> int:
        """``--max-model-len``: each request's own, prompt and output together."""
        return model.ctx_size or self.check_options(model).max_model_len

    def sequence_limit(self, model: "ServedModel") -> int:
        """``--max-num-seqs``: ``parallel``, else the one in its server or extra arguments
        (``--max-num-seqs N`` or ``--max-num-seqs=N``; the last one, as vLLM reads them), else
        :attr:`default_max_num_seqs`."""
        if model.parallel:
            return model.parallel
        args = (*model.server_args, *model.options.get("extra_args", ()))
        said = None
        for index, arg in enumerate(args):
            if arg == "--max-num-seqs":
                said = args[index + 1] if index + 1 < len(args) else None
            elif arg.startswith("--max-num-seqs="):
                said = arg.partition("=")[2]
        try:
            return max(1, int(said)) if said is not None else self.default_max_num_seqs
        except ValueError:
            return self.default_max_num_seqs
