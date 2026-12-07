"""``python -m omnia_infer.workers.tts``: the text-to-speech worker's process (``app.main``)."""

import sys

from omnia_infer.workers.tts.app import main

sys.exit(main())
