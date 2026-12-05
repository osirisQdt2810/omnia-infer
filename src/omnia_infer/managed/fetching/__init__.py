"""Getting pinned files onto disk: downloaded and verified atomically, unpacked safely, and put
into a managed home whole.

    fetch.py      PinnedFetch: one pinned file, its size and SHA-256, or nothing
    progress.py   JsonLines: progress as JSON lines
    archive.py    Archive: unpacking that cannot write outside its folder
    disk.py       DiskSpace: the room a fetch takes, asked before it starts
    installer.py  Installer: a pinned build or model, into the home
"""

from omnia_infer.managed.fetching.archive import Archive, UnsafeArchive
from omnia_infer.managed.fetching.disk import DiskFull, DiskSpace
from omnia_infer.managed.fetching.fetch import FetchError, PinnedFetch
from omnia_infer.managed.fetching.installer import Installer
from omnia_infer.managed.fetching.progress import JsonLines, Progress

__all__ = ["Archive", "DiskFull", "DiskSpace", "FetchError", "Installer", "JsonLines",
           "PinnedFetch", "Progress", "UnsafeArchive"]
