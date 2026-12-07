"""Who owns a process on a GPU: this server's own OS user, or anyone else.

``[devices] exclusive`` (on by default) places a model only on a GPU whose every compute process
is this server's own user's. A probe that sees the processes on its devices (NVIDIA, ROCm) asks
:class:`ProcessOwners` about each pid; an owner that cannot be read is never ours, so a wrong
answer fails towards NOT starting. Nothing here ever signals, or otherwise touches, a process.

Holds: ``ProcessOwners`` (the ABC and ``for_platform()``), ``PosixOwners``, ``WindowsOwners``.
"""

from __future__ import annotations

import abc
import os
from typing import Optional


class ProcessOwners(abc.ABC):
    """Whether a process belongs to the OS user this server runs as."""

    @classmethod
    def for_platform(cls) -> ProcessOwners:
        """The reader for this operating system."""
        return WindowsOwners() if os.name == "nt" else PosixOwners()

    @abc.abstractmethod
    def ours(self, pid: int) -> bool:
        """True only when ``pid``'s owner was read and is this server's user: a process that is
        gone, hidden (another container's), or not readable is not ours."""

    def count(self, pids: list[int]) -> tuple[int, int]:
        """``(ours, foreign)`` among ``pids``; a pid that could not be read (0 or less) is
        another's."""
        own = sum(1 for pid in pids if pid > 0 and self.ours(pid))
        return own, len(pids) - own


class PosixOwners(ProcessOwners):
    """Linux: the owner of ``/proc/<pid>``, against ``os.getuid()``."""

    def __init__(self, uid: Optional[int] = None, proc: str = "/proc") -> None:
        self.uid = os.getuid() if uid is None else uid
        self.proc = proc

    def ours(self, pid: int) -> bool:
        try:
            return os.stat(f"{self.proc}/{pid}").st_uid == self.uid
        except (OSError, ValueError):
            return False


class WindowsOwners(ProcessOwners):
    """Windows: the user in the process's access token, against this process's own.

    The desktop's own service accounts (Window Manager ``S-1-5-90-*``, Font Driver Host
    ``S-1-5-96-*``) are not another person: a GPU the display compositor holds a context on is
    still this user's own desktop GPU.
    """

    #: The SID prefixes of the desktop's own virtual accounts.
    DESKTOP_ACCOUNTS = ("S-1-5-90-", "S-1-5-96-")

    def __init__(self) -> None:
        self._own_sid = self.sid_of(os.getpid())

    def ours(self, pid: int) -> bool:
        if self._own_sid is None:
            return False
        sid = self.sid_of(pid)
        return sid is not None and (sid == self._own_sid or sid.startswith(self.DESKTOP_ACCOUNTS))

    @staticmethod
    def sid_of(pid: int) -> Optional[str]:
        """The string SID of ``pid``'s user; None when it cannot be read (no access, gone)."""
        try:
            return _token_user_sid(pid)
        except Exception:  # noqa: BLE001 - unreadable is "not ours", never a crash
            return None


def _token_user_sid(pid: int) -> Optional[str]:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.LocalFree.argtypes = (ctypes.c_void_p,)
    advapi32.OpenProcessToken.argtypes = (wintypes.HANDLE, wintypes.DWORD,
                                          ctypes.POINTER(wintypes.HANDLE))
    advapi32.GetTokenInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                             wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))
    advapi32.ConvertSidToStringSidW.argtypes = (ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR))
    query_limited_information, token_query, token_user = 0x1000, 0x0008, 1

    process = kernel32.OpenProcess(query_limited_information, False, pid)
    if not process:
        return None
    try:
        token = wintypes.HANDLE()
        if not advapi32.OpenProcessToken(process, token_query, ctypes.byref(token)):
            return None
        try:
            size = wintypes.DWORD()
            advapi32.GetTokenInformation(token, token_user, None, 0, ctypes.byref(size))
            buffer = ctypes.create_string_buffer(size.value)
            if not advapi32.GetTokenInformation(token, token_user, buffer, size,
                                                ctypes.byref(size)):
                return None
            # TOKEN_USER starts with SID_AND_ATTRIBUTES, whose first field is the PSID.
            sid = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_void_p))[0]
            text = wintypes.LPWSTR()
            if not advapi32.ConvertSidToStringSidW(sid, ctypes.byref(text)):
                return None
            try:
                return text.value
            finally:
                kernel32.LocalFree(ctypes.cast(text, ctypes.c_void_p))
        finally:
            kernel32.CloseHandle(token)
    finally:
        kernel32.CloseHandle(process)
