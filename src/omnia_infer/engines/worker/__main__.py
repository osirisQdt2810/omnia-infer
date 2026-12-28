"""``python -m omnia_infer.engines.worker <module>:<Class>``: an engine's process."""

import sys

from omnia_infer.engines.worker.run import main

sys.exit(main())
