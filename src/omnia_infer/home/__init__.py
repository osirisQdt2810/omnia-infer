"""One deployment's home folder (§2.9).

    home_layout.py     HomeLayout: config.toml, engines/, models/, bin/, runtime/, state/
    home_lock.py       HomeLock: one gateway per home (state/gateway.lock, pid + port)
    selection_store.py SelectionStore: [selection] in config.toml <-> a selection table

``migration/`` (0.3/0.4/0.5 homes onto this layout) is not part of this PR; a home created
fresh by ``omnia-infer init`` on 0.6 works today, and 0.5 configs keep working untouched
(§2.9's hand-config path). Migrating an existing 0.3/0.4/0.5 *managed* home onto the 0.6 layout
is tracked as follow-up work before that upgrade path ships.
"""

from omnia_infer.home.home_layout import HomeLayout
from omnia_infer.home.home_lock import HomeInUse, HomeLock
from omnia_infer.home.selection_store import SelectionStore

__all__ = ["HomeInUse", "HomeLayout", "HomeLock", "SelectionStore"]
