"""``python -m omnia_infer.engines.embeddings.worker``: the sentence-embedding worker's process
(``app.main``)."""

import sys

from omnia_infer.engines.embeddings.worker.app import main

sys.exit(main())
