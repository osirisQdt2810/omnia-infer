"""``python -m omnia_infer.engines.stt.worker``: the speech-recognition worker's process
(``app.main``)."""

import sys

from omnia_infer.engines.stt.worker.app import main

sys.exit(main())
