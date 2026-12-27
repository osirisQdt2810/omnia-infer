"""``python -m omnia_infer.engines.image.worker``: the image worker's process (``app.main``)."""

import sys

from omnia_infer.engines.image.worker.app import main

sys.exit(main())
