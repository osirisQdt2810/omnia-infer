"""``python -m omnia_infer.engines.tts.worker``: the text-to-speech worker's process (``app.main``)."""

import sys

from omnia_infer.engines.tts.worker.app import main

sys.exit(main())
