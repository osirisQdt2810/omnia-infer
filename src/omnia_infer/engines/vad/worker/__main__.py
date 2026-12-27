"""``python -m omnia_infer.engines.vad.worker``: the voice-activity worker's process (``app.main``)."""

import sys

from omnia_infer.engines.vad.worker.app import main

sys.exit(main())
