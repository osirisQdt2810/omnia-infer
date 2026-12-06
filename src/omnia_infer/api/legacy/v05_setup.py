"""``V05Setup``: ``GET``/``PUT /setup`` and ``DELETE /setup/job`` the way 0.4-0.5 Omnia reads
them (:mod:`omnia.core.runtime.omnia_infer.report.setup_job`).

0.5's job had a state per download step (``fetching``/``applying``/``loading``); 0.6's
``Job`` is coarser (``queued``/``running``/``done``/``failed``/``cancelled``). Both ``queued``
and ``running`` map to ``fetching`` here — the one state 0.5's card keeps polling on, and the
only one it shows a percent for — which is close enough: a selection job IS mostly a download,
and the apply/warm tail of it is quick.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from omnia_infer_client.schemas.admin.selection import ModelChoice, SelectionUpdate

from omnia_infer.api.legacy.v05_error_map import V05Refused, to_v05_code
from omnia_infer.services.failures import BadRequest

if TYPE_CHECKING:
    from omnia_infer.services.jobs import Job, JobBoard

#: 0.6 ``Job.state`` -> 0.5's own state word.
_STATE = {"queued": "fetching", "running": "fetching", "done": "done", "failed": "failed",
         "cancelled": "cancelled"}
#: The job kinds ``GET /setup`` follows (a model prepare is not part of 0.5's setup flow).
_SETUP_JOB_KINDS = frozenset({"selection", "migrate"})


class V05Setup:
    def __init__(self, job_board: "JobBoard") -> None:
        self.job_board = job_board

    def status(self, selection_payload: dict[str, Any]) -> dict[str, Any]:
        job = self._last_setup_job()
        return {"selection": selection_payload, "job": self._job_payload(job)}

    def cancel(self) -> dict[str, Any]:
        job = self._last_setup_job()
        if job is None or job.state not in ("queued", "running"):
            raise V05Refused("there is no download to cancel", "no_job", 409)
        self.job_board.cancel(job.id)
        return {"cancelled": True}

    def _last_setup_job(self) -> Optional["Job"]:
        for job in self.job_board.list():
            if job.kind in _SETUP_JOB_KINDS:
                return job
        return None

    @staticmethod
    def _job_payload(job: Optional["Job"]) -> dict[str, Any]:
        if job is None:
            return {}
        return {"id": job.id, "state": _STATE.get(job.state, job.state), "step": "model",
               "name": job.target, "percent": round(job.percent),
               "error": job.message, "error_code": to_v05_code(job.error_code or "")}

    @staticmethod
    def parse_update(body: dict[str, Any]) -> SelectionUpdate:
        """0.4's ``{"mode", "text": "<id>", "stt": ["<id>", ...]}`` or 0.5's ``{"text":
        {"model","mode"}, "stt": [{"model","mode"}, ...]}`` -> one :class:`SelectionUpdate`.

        Raises:
            BadRequest: a kind is a bare id with no mode anywhere (0.4's ``mode`` not given
                either) — there is nothing to serve it in.
        """
        if not isinstance(body, dict):
            raise BadRequest("the setup body must be a JSON object")
        server_mode = body.get("mode") if isinstance(body.get("mode"), str) else None
        return SelectionUpdate(
            text=V05Setup._single(body.get("text"), server_mode),
            stt=V05Setup._many(body.get("stt"), server_mode),
            image=V05Setup._single(body.get("image"), server_mode),
            load=bool(body.get("load", True)))

    @staticmethod
    def _single(raw: Any, server_mode: Optional[str]) -> Optional[ModelChoice]:
        if raw is None:
            return None
        if isinstance(raw, str):
            return V05Setup._choice(raw, None, server_mode)
        if isinstance(raw, dict) and raw.get("model"):
            return V05Setup._choice(str(raw["model"]), raw.get("mode"), server_mode)
        raise BadRequest(f"not a model choice: {raw!r}")

    @staticmethod
    def _many(raw: Any, server_mode: Optional[str]) -> Optional[tuple]:
        if raw is None:
            return None
        if not isinstance(raw, list):
            raise BadRequest(f"not a list of model choices: {raw!r}")
        return tuple(choice for choice in (V05Setup._single(item, server_mode) for item in raw)
                    if choice is not None)

    @staticmethod
    def _choice(model: str, own_mode: Any, server_mode: Optional[str]) -> ModelChoice:
        mode = own_mode if isinstance(own_mode, str) and own_mode else server_mode
        if not mode:
            raise BadRequest(f"{model!r} has no mode, and no server-wide \"mode\" was given")
        return ModelChoice(model, mode)
