"""``python -m omnia_infer.workers.vad``: the voice-activity worker's process (``app.main``)."""

import sys

from omnia_infer.workers.vad.app import main

sys.exit(main())
