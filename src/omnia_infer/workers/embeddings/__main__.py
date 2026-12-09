"""``python -m omnia_infer.workers.embeddings``: the sentence-embedding worker's process
(``app.main``)."""

import sys

from omnia_infer.workers.embeddings.app import main

sys.exit(main())
