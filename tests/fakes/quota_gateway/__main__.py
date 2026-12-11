"""``python -m tests.fakes.quota_gateway --url U --id G``: :func:`gateway.main`."""

import sys

from tests.fakes.quota_gateway.gateway import main

sys.exit(main())
