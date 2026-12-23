"""``python -m omnia_infer.workers.ocr``: the text-recognition worker's process
(``app.main``)."""

import sys

from omnia_infer.workers.ocr.app import main

sys.exit(main())
