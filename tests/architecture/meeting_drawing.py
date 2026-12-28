"""What docs/architecture.md draws of the places where the boxes meet ("The flow"), read from the
code: each question a box asks of another is one abstract class, and two classes answer it, one in
the same process and one over a line."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import omnia_infer
from omnia_infer.agent.local.in_process import LocalAgent
from omnia_infer.agent.processes.engine_process import EngineProcess
from omnia_infer.coordinator.admission import PoolAdmission
from omnia_infer.coordinator.agents.remote import RemoteAgent
from omnia_infer.coordinator.agents.sessions.run import RemoteRun
from omnia_infer.coordinator.publisher import RoutePublisher
from omnia_infer.coordinator.quota.ledger import QuotaLedger
from omnia_infer.coordinator.replicas.grant import PoolGrant
from omnia_infer.core.contracts.admission.grant import Admission, Grant
from omnia_infer.core.contracts.agent.node import NodeAgent
from omnia_infer.core.contracts.agent.supervising import ReplicaRun
from omnia_infer.core.contracts.quota.source import QuotaSource
from omnia_infer.core.contracts.routing.source import RouteTableSource
from omnia_infer.gateway.link.admission import LineAdmission, LineGrant
from omnia_infer.gateway.link.copies import LeasedQuotaSource, WatchedRouteTable
from omnia_infer.gateway.link.directory import LineModels
from omnia_infer.gateway.pipeline.stages.resolve import Models, ModelsHere

FOLDER = Path(omnia_infer.__file__).parent


class MeetingDrawing:
    #: Question -> who answers it in the same process, and who over a line; in a request's order.
    ANSWERS: dict[type, tuple[type, type]] = {
        Models: (ModelsHere, LineModels), QuotaSource: (QuotaLedger, LeasedQuotaSource),
        Admission: (PoolAdmission, LineAdmission), Grant: (PoolGrant, LineGrant),
        RouteTableSource: (RoutePublisher, WatchedRouteTable),
        NodeAgent: (LocalAgent, RemoteAgent), ReplicaRun: (EngineProcess, RemoteRun)}

    def mermaid(self) -> str:
        here, line = zip(*self.ANSWERS.values(), strict=True)
        return "\n".join([
            "flowchart LR",
            *self._column("here", "in the same process", map(self._answer, here)),
            *self._column("asked", "the question", map(self._question, self.ANSWERS)),
            *self._column("line", "over a line", map(self._answer, line)),
            *(f"    {a.__name__} --- {asked.__name__} --- {b.__name__}"
              for asked, (a, b) in self.ANSWERS.items())]) + "\n"

    @staticmethod
    def _column(name: str, title: str, boxes) -> list[str]:
        return [f'    subgraph {name}["{title}"]', *(f"        {box}" for box in boxes), "    end"]

    @classmethod
    def _question(cls, asked: type) -> str:
        first = " ".join(inspect.cleandoc(asked.__dict__["__doc__"]).split()).split(". ")[0]
        says = re.sub(r":\w+:|`", "", first).rstrip(".")
        return (f'{asked.__name__}["<b>{asked.__name__}</b><br/>{cls._file(asked)}<br/>{says}.<br/>'
                f'<i>to write: {", ".join(sorted(asked.__abstractmethods__))}</i>"]')

    @classmethod
    def _answer(cls, answer: type) -> str:
        return f'{answer.__name__}(["<b>{answer.__name__}</b><br/>{cls._file(answer)}"])'

    @staticmethod
    def _file(cls: type) -> str:
        return Path(inspect.getfile(cls)).relative_to(FOLDER).as_posix()
