"""``CalibrateStep``: measures how fast an engine decodes on this machine, so every later speed
estimate on that engine, mode and device is corrected by it (1.1, D40). Runs after a prepare's
``EnsureEngineStep``, after a fetch's ``FetchWeightsStep`` (only while nothing was measured
yet), and for ``omnia-infer models calibrate``.

It loads the smallest installed text model of the engine in the mode through the normal pool
path (placement, ``[devices] max_gpus``, exclusivity), sends one short warm-up, then one fixed
prompt of about 512 tokens asking for 64 tokens with ``ignore_eos``, streamed. The first content
chunk's time is the prompt's; the chunks after it give the decode rate. The model is unloaded
again, and ``measured / roofline at efficiency 1`` is written to the ``CalibrationBook``.

It never fails its job: a busy device or no installed model is ``skipped``, an engine that does
not start or answer is ``failed``, and more than :attr:`CalibrateStep.budget_seconds` is
``timeout``; each is logged and counted (``omnia_infer_calibrations_total``).

Holds: ``StreamTiming``, ``CalibrateStep``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import time
from typing import TYPE_CHECKING, AsyncIterator, Callable, ClassVar, Optional

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.coordinator.admin.jobs.base import JobStep
from omnia_infer.core.devices import DeviceError

if TYPE_CHECKING:
    from omnia_infer.coordinator.admin.jobs.base import CancelToken, MonotonicProgress
    from omnia_infer.coordinator.metrics import CalibrationMetrics
    from omnia_infer.coordinator.models.installed import InstalledModels
    from omnia_infer.core.contracts.admission.grant import Forward
    from omnia_infer.core.devices.compatibility.environment import Environment
    from omnia_infer.library.catalog.models import ModelSpec, ModelVariant
    from omnia_infer.library.catalog.offer import SpeedEstimator
    from omnia_infer.library.install.state import CalibrationBook

_LOG = logging.getLogger(__name__)
#: About 512 tokens of plain text in every tokenizer the catalog's models use.
_PROMPT = ("Read the following words and then write a long story about them. "
           + " ".join(["river mountain forest window garden morning letter"] * 70))


@dataclasses.dataclass(frozen=True)
class StreamTiming:
    """What one streamed chat reply took: to its first content chunk, and the rate after it."""

    first_token_seconds: float
    tokens_per_second: float
    chunks: int

    @classmethod
    async def read(cls, lines: AsyncIterator[str], began: float,
                   clock: Callable[[], float] = time.perf_counter) -> "StreamTiming":
        """Reads an OpenAI-style SSE stream to its end; ``began``: when the request was sent,
        on ``clock``. One content chunk is one token (llama.cpp, MLX and vLLM stream so)."""
        stamps: list[float] = []
        async for line in lines:
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                choices = json.loads(payload).get("choices") or [{}]
            except (ValueError, AttributeError):
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                stamps.append(clock())
        if not stamps:
            return cls(0.0, 0.0, 0)
        span = stamps[-1] - stamps[0]
        rate = (len(stamps) - 1) / span if len(stamps) > 1 and span > 0 else 0.0
        return cls(stamps[0] - began, rate, len(stamps))


class CalibrateStep(JobStep):
    #: The whole measurement, the model's load included.
    budget_seconds: ClassVar[float] = 30.0
    max_tokens: ClassVar[int] = 64
    #: How often a running calibration looks at its job's cancel.
    poll_seconds: ClassVar[float] = 0.2

    def __init__(self, engine: str, mode: str, env: "Environment",
                 installed: "InstalledModels", book: "CalibrationBook",
                 estimator: "SpeedEstimator", forward: "Forward", *,
                 metrics: Optional["CalibrationMetrics"] = None,
                 model_id: str = "", refresh: bool = True) -> None:
        """``forward``: how a model is asked, as any request is. ``model_id``: the model to load
        ("" for the smallest installed); ``refresh`` False skips an engine, mode and device
        already measured (a fetch's)."""
        self.engine = engine
        self.mode = mode
        self.env = env
        self.installed = installed
        self.book = book
        self.estimator = estimator
        self._forward = forward
        self.metrics = metrics
        self.model_id = model_id
        self.refresh = refresh
        #: ``measured`` | ``skipped`` | ``failed`` | ``timeout``, once it has run.
        self.outcome = ""
        self.timing: Optional[StreamTiming] = None

    async def run(self, progress: "MonotonicProgress", cancel: "CancelToken") -> None:
        if cancel.cancelled:
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.budget_seconds
        task = asyncio.ensure_future(self._calibrate())
        try:
            while not task.done():
                if cancel.cancelled or loop.time() >= deadline:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    self.outcome = "skipped" if cancel.cancelled else "timeout"
                    break
                await asyncio.wait({task}, timeout=min(self.poll_seconds,
                                                       max(0.0, deadline - loop.time())))
            else:
                self.outcome = task.result()
        except Exception as exc:  # noqa: BLE001 - a calibration never fails its job
            _LOG.warning("calibration of %s (%s) failed: %s", self.engine, self.mode, exc)
            self.outcome = "failed"
        finally:
            if not task.done():
                task.cancel()
        _LOG.info("calibration of %s (%s): %s", self.engine, self.mode, self.outcome)
        if self.metrics is not None:
            self.metrics.calibrated(self.engine, self.mode, self.outcome)

    async def _calibrate(self) -> str:
        mode = Mode(self.mode)
        if not self.refresh and self.book.efficiency(
                self.engine, self.mode, self.estimator.device_key(mode, self.env)) is not None:
            return "skipped"
        picked = self._model(mode)
        if picked is None or await self._busy(mode):
            return "skipped"
        spec, variant = picked
        manager = self.installed.model_manager
        ref = ModelRef(spec.id, mode)
        registered = manager.registered(ref)
        self.installed.ensure(ref)
        try:
            timing, device_id = await self._measure(ref)
        finally:
            await manager.pool(ref).stop_all("calibrated")
            if not registered:
                manager.unregister(ref)
        ideal = self.estimator.ideal(variant, mode, self.env, device_id or None)
        if timing.tokens_per_second <= 0 or not ideal:
            return "failed"
        self.timing = timing
        self.book.record(self.engine, self.mode,
                         self.estimator.device_key(mode, self.env, device_id or None),
                         measured_tps=timing.tokens_per_second, estimated_tps=ideal,
                         model_id=spec.id)
        return "measured"

    def _model(self, mode: Mode) -> Optional[tuple["ModelSpec", "ModelVariant"]]:
        """The named model, or the smallest installed one of this engine in ``mode``, of those
        whose tokens have a cost to be measured against."""
        found = []
        for spec in self.installed.catalog.models():
            if self.model_id and spec.id != self.model_id:
                continue
            state = self.installed.state(spec, mode, self.env)
            variant = state.variant
            if variant is not None and variant.engine == self.engine \
                    and variant.cost is not None and state.usable:
                found.append((variant.size, spec.id, spec, variant))
        if not found:
            return None
        _size, _id, spec, variant = min(found, key=lambda row: (row[0], row[1]))
        return spec, variant

    async def _busy(self, mode: Mode) -> bool:
        """Whether a model already computes in ``mode`` here: one of ours, or (a GPU) any
        compute process at all, another user's included."""
        manager = self.installed.model_manager
        if any(row.ref.mode is mode and (row.running or row.starting)
               for row in manager.occupancy()):
            return True
        if mode is Mode.CPU:
            return False
        for name, probe in manager.probes.items():
            if name == "cpu":
                continue
            try:
                devices = await asyncio.to_thread(probe.effective_devices)
            except DeviceError:
                return True
            if any(d.has_compute_apps or d.foreign_apps for d in devices):
                return True
        return False

    async def _measure(self, ref: ModelRef) -> tuple[StreamTiming, str]:
        """One warm-up (the load), then the timed request; where it ran."""
        headers = {"content-type": "application/json"}
        warm = {"model": ref.id, "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 1, "stream": False}
        await self._forward(ref, "POST", "/v1/chat/completions",
                            json.dumps(warm).encode("utf-8"), headers)
        timed = {"model": ref.id, "messages": [{"role": "user", "content": _PROMPT}],
                 "max_tokens": self.max_tokens, "stream": True, "ignore_eos": True,
                 "temperature": 0}
        began = time.perf_counter()
        response, grant = await self._forward(ref, "POST", "/v1/chat/completions",
                                              json.dumps(timed).encode("utf-8"), headers)
        streamed = "text/event-stream" in response.headers.get("content-type", "")
        try:
            timing = (await StreamTiming.read(response.aiter_lines(), began)
                      if streamed and response.status_code == 200 else StreamTiming(0.0, 0.0, 0))
        finally:
            await response.aclose()
            grant.stream_ended()
        device_id, _offload = self.installed.model_manager.seat_of(ref)
        return timing, device_id
