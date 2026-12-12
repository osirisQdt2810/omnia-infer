"""Windows: a model's processes live in a job object that kills them when it is closed.

Windows has no process groups to signal. A job object is the closest thing and a stronger one:
every process the leader starts joins the leader's job, and the job is created with
``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``, so when the gateway goes away for ANY reason, a crash or
being killed from Task Manager included, Windows closes its handle and ends every model with it.

A stop asks first: the leader runs in a process group of its own (``CREATE_NEW_PROCESS_GROUP``)
and gets CTRL_BREAK, which ends a console program. That needs a console to send it through; a
gateway started without one (by Omnia, say) cannot ask, and ends the job at once instead.

Holds: ``JobApi``, ``WindowsJob``.
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import time
from typing import Any, Optional, Sequence

from omnia_infer.core.process.tree import Output, ProcessTree

#: The process gets no console window of its own (it has none to share).
CREATE_NO_WINDOW = 0x08000000
#: The process leads a console process group, so CTRL_BREAK reaches it and only it.
CREATE_NEW_PROCESS_GROUP = 0x00000200
#: The exit code every process in a job ended with :meth:`WindowsJob.kill` gets.
KILLED_EXIT_CODE = 1


class JobApi:
    """The few Win32 calls a job takes, through ctypes. A stand-in replaces it in tests."""

    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    _JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION = 1
    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    _PROCESS_TERMINATE = 0x0001
    _PROCESS_SET_QUOTA = 0x0100

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                        ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IoCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BasicLimits),
                        ("IoInfo", IoCounters),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        class Accounting(ctypes.Structure):
            _fields_ = [("TotalUserTime", ctypes.c_int64),
                        ("TotalKernelTime", ctypes.c_int64),
                        ("ThisPeriodTotalUserTime", ctypes.c_int64),
                        ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                        ("TotalPageFaultCount", wintypes.DWORD),
                        ("TotalProcesses", wintypes.DWORD),
                        ("ActiveProcesses", wintypes.DWORD),
                        ("TotalTerminatedProcesses", wintypes.DWORD)]

        k32: Any = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID,
                                                wintypes.DWORD]
        k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID,
                                                  wintypes.DWORD, wintypes.LPDWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.GetConsoleWindow.restype = wintypes.HWND
        self._ctypes, self._k32 = ctypes, k32
        self._ExtendedLimits, self._Accounting = ExtendedLimits, Accounting

    def _check(self, ok: Any, what: str) -> None:
        if not ok:
            raise self._ctypes.WinError(self._ctypes.get_last_error(), f"{what} failed")

    def create(self) -> int:
        """A new job whose processes are killed when its last handle closes."""
        job = self._k32.CreateJobObjectW(None, None)
        self._check(job, "CreateJobObject")
        limits = self._ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = self._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        try:
            self._check(self._k32.SetInformationJobObject(
                job, self._JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, self._ctypes.byref(limits),
                self._ctypes.sizeof(limits)), "SetInformationJobObject")
        except OSError:
            self._k32.CloseHandle(job)
            raise
        return job

    def assign(self, job: int, pid: int) -> None:
        """Put the process ``pid`` in ``job``; the processes it starts from then on join too."""
        process = self._k32.OpenProcess(self._PROCESS_SET_QUOTA | self._PROCESS_TERMINATE,
                                        False, pid)
        self._check(process, "OpenProcess")
        try:
            self._check(self._k32.AssignProcessToJobObject(job, process),
                        "AssignProcessToJobObject")
        finally:
            self._k32.CloseHandle(process)

    def terminate(self, job: int) -> None:
        """End every process in ``job``; nothing to do for a job already empty."""
        self._k32.TerminateJobObject(job, KILLED_EXIT_CODE)

    def active_processes(self, job: int) -> int:
        info = self._Accounting()
        self._check(self._k32.QueryInformationJobObject(
            job, self._JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION, self._ctypes.byref(info),
            self._ctypes.sizeof(info), None), "QueryInformationJobObject")
        return int(info.ActiveProcesses)

    def close(self, job: int) -> None:
        self._k32.CloseHandle(job)

    def has_console(self) -> bool:
        return bool(self._k32.GetConsoleWindow())

    def send_break(self, pid: int) -> None:
        """CTRL_BREAK to the console process group ``pid`` leads.

        Only meaningful with a console (:meth:`has_console`): without one it may return without
        an error and still reach no one.

        Raises:
            OSError: when the break cannot be sent.
        """
        os.kill(pid, signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]


class WindowsJob(ProcessTree):
    """A launched model's processes, held in a job object the gateway owns.

    Unlike a POSIX group id, the job's handle is the gateway's own and is never given to anyone
    else, so the job can be ended at any time without the risk of reaching a stranger. When the
    leader is found exited, what is left of the job is ended then, as on POSIX.
    """

    #: The Win32 calls, made once per gateway; a test sets its stand-in here.
    api: Optional[JobApi] = None

    def __init__(self, leader: subprocess.Popen, job: int, api: JobApi) -> None:
        super().__init__(leader)
        self._job: Optional[int] = job
        self._api = api

    @classmethod
    def _shared_api(cls) -> JobApi:
        if WindowsJob.api is None:
            WindowsJob.api = JobApi()
        return WindowsJob.api

    @classmethod
    def launch(cls, argv: Sequence[str], *, env: dict[str, str], stdout: Output,
               stderr: Output, pass_fds: Sequence[int] = ()) -> WindowsJob:
        """Create the job, start the leader, and put it in the job. ``pass_fds`` is POSIX's
        alone: a socket reaches a Windows process shared for its pid instead.

        The leader runs a moment before it joins: what it starts in that moment escapes the job.
        A model server loads its weights before it starts any worker, so nothing does.
        """
        api = cls._shared_api()
        job = api.create()
        # Without a console to share, a console program opens a window of its own: none.
        flags = CREATE_NEW_PROCESS_GROUP | (0 if api.has_console() else CREATE_NO_WINDOW)
        try:
            # No stdin. The gateway's may be a pipe its own thread is blocked reading (serve
            # --exit-with-stdin), and Windows serialises synchronous I/O on one pipe: a child
            # sharing it hangs in its first look at stdin, before it ever serves.
            leader = subprocess.Popen(list(argv), env=env, stdin=subprocess.DEVNULL,
                                      stdout=stdout, stderr=stderr, creationflags=flags)
        except BaseException:
            api.close(job)
            raise
        try:
            api.assign(job, leader.pid)
        except BaseException as exc:
            if isinstance(exc, OSError) and leader.poll() is not None:
                # Gone before it could join (a bad binary): the start reports its exit code.
                return cls(leader, job, api)
            leader.kill()
            leader.wait()
            api.close(job)
            raise
        return cls(leader, job, api)

    def poll(self) -> Optional[int]:
        code = self.leader.poll()
        if code is not None and not self.over:
            self.over = True
            self.kill()
        return code

    def terminate(self) -> None:
        """CTRL_BREAK to the leader's process group; with no console to send it, :meth:`kill`.

        The console is checked first, not inferred from the break failing: a gateway started
        without one (``CREATE_NO_WINDOW``, as Omnia does) has ``os.kill(pid, CTRL_BREAK_EVENT)``
        return without an error and reach no one, and the stop then sat out the whole grace
        period, a model holding its memory, before the job was ended.
        """
        if self.poll() is not None:
            return
        if not self._api.has_console():
            self.kill()
            return
        try:
            self._api.send_break(self.leader.pid)
        except OSError:
            self.kill()

    def kill(self) -> None:
        if self._job is not None:
            self._api.terminate(self._job)

    async def gone(self, within: float) -> bool:
        """Whether the job is empty within ``within`` seconds. Its handle is closed either way:
        a tree is only waited for once it is over, and what a closed job still holds dies with
        it, so a member wedged past the deadline does not cost the gateway a handle."""
        deadline = time.monotonic() + within
        while True:
            if self._job is None or self._api.active_processes(self._job) == 0:
                self._close()
                return True
            if time.monotonic() >= deadline:
                self._close()
                return False
            await asyncio.sleep(0.05)

    def _close(self) -> None:
        job, self._job = self._job, None
        if job is not None:
            self._api.close(job)
