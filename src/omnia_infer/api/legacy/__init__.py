"""0.3-0.5 Omnia's own paths, kept for one release (§2.8, D1-D8's own cutover plan).

    v05_routes.py         V05Routes: the router — ``/capabilities``, ``/setup[/job]``,
                          ``/status``, ``/settings``, ``/stop``
    v05_capabilities.py   V05Capabilities: ``GET /capabilities``'s body, from 0.6's services
    v05_setup.py          V05Setup: ``/setup``'s body and its 0.4/0.5 request shapes
    v05_error_map.py       to_v05_code, V05Refused: 0.5's own error vocabulary

Every 0.6 client speaks ``/admin/*``/``/v1/*`` directly; this package exists only so a learner
or server still on 0.5-pinned Omnia (AnkiWeb's current build) keeps working through the same
re-initialised 0.6 server, until Omnia itself moves to the 0.6 client (one release, §6).
"""

from omnia_infer.api.legacy.v05_capabilities import V05Capabilities
from omnia_infer.api.legacy.v05_error_map import V05Refused, to_v05_code
from omnia_infer.api.legacy.v05_routes import V05Routes
from omnia_infer.api.legacy.v05_setup import V05Setup

__all__ = ["V05Capabilities", "V05Refused", "V05Routes", "V05Setup", "to_v05_code"]
