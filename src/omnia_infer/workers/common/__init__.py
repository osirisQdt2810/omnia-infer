"""What every engine-side worker shares: ENGINE-SIDE code, so stdlib-only (plus ``forms``,
``workers.*`` and ``omnia_infer_client`` — never FastAPI/uvicorn, which an engine's own venv
does not install, §2.2).

    worker_server.py  WorkerServer: a stdlib HTTP front — ``/health``, routes, idle exit,
                      exit-with-parent
    worker_args.py    WorkerArgs: the host/port/idle-exit/exit-with-parent flags every worker
                      takes
    audio_encoder.py  AudioEncoder: PCM -> wav/mp3/opus/flac (``wave`` always; ``av`` lazily)
    pinned_files.py   PinnedFiles: fetch + verify one asset by size and SHA-256 (ADR-029's rules)
    process_title.py  retitle(): a neutral process title on a shared box (``setproctitle``)
"""

from omnia_infer.workers.common.audio_encoder import AudioEncoder
from omnia_infer.workers.common.pinned_files import AssetError, PinnedFiles
from omnia_infer.workers.common.process_title import retitle
from omnia_infer.workers.common.worker_args import WorkerArgs
from omnia_infer.workers.common.worker_server import RequestError, WorkerServer

__all__ = ["AssetError", "AudioEncoder", "PinnedFiles", "RequestError", "WorkerArgs",
           "WorkerServer", "retitle"]
