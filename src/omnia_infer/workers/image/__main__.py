"""``python -m omnia_infer.workers.image``: the image worker's process (``app.main``)."""

import sys

from omnia_infer.workers.image.app import main

sys.exit(main())
