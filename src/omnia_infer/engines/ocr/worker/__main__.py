"""``python -m omnia_infer.engines.ocr.worker``: the text-recognition worker's process
(``app.main``)."""

import sys

from omnia_infer.engines.ocr.worker.app import main

sys.exit(main())
