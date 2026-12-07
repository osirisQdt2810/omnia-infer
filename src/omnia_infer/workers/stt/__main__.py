"""``python -m omnia_infer.workers.stt``: the speech-recognition worker's process (``app.main``)."""

import sys

from omnia_infer.workers.stt.app import main

sys.exit(main())
