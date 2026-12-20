"""Windows: one AppContainer per run (#310).

The runner is created with ``CreateProcessW`` (Python's ``subprocess`` cannot pass ``PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES``)
inside an AppContainer that exists for this run only, with one custom capability and no network capability, and inside a nested
job object that kills the whole process tree. Nothing here needs administrator rights: the worker runs as the connector's service
account, which may create AppContainer profiles for itself and change the access list of folders it owns.

What a runner can reach:

* its run's folders, through inheritable access entries for the run's AppContainer SID, set on the empty folders before anything is
  staged (``scratch/data`` read, ``scratch/runner`` modify); no other run's SID has one, so a sibling run is denied;
* the runtime layers and the model weights, through the capability ``cvfoundryTrainingRunner`` (the connector grants it, #311);
* the operating system's own libraries (read and execute), which any process needs to start;
* a window station and desktop: ``user32`` cannot initialise without one (the spike, #310: ``_ctypes`` fails to load), so each run's
  SID is added to the service's own window station and desktop and removed again when the run ends.

Everything else is denied, the network included: no ``internetClient`` or other network capability is given.

An LPAC (less privileged AppContainer) was tried first and does not work with torch on this machine (the spike), so the mode is
``appcontainer``.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from ctypes import wintypes as wt
from pathlib import Path

CAPABILITY_NAME = "cvfoundryTrainingRunner"  # a seam: the connector grants exactly this name (#311)
PROFILE_PREFIX = "CVFoundry.Runner."
MODE = "appcontainer"
ACTIVE_PROCESS_LIMIT = 64
GROUP_GONE_SECONDS = 5.0

# Access masks (winnt.h). FILE_GENERIC_READ | FILE_GENERIC_EXECUTE, and the same plus write and delete.
READ_EXECUTE = 0x1200A9
MODIFY = 0x1301BF
INHERIT_BOTH = 3  # SUB_CONTAINERS_AND_OBJECTS_INHERIT
# The service's window station and desktop are shared with the runner for the length of its run (owner decision on #310, option A; a
# private station per run is the follow-up). Only what a process needs to load its libraries and the CUDA driver: no clipboard, no
# global atoms, no screen reads, no exit-windows, no hooks, no journalling, no writing objects, no desktop switching.
WINSTA_MASK = 0x20000 | 0x1 | 0x2 | 0x100  # READ_CONTROL | ENUMDESKTOPS | READATTRIBUTES | ENUMERATE
DESKTOP_MASK = 0x20000 | 0x1 | 0x2 | 0x4 | 0x40  # READ_CONTROL | READOBJECTS | CREATEWINDOW | CREATEMENU | ENUMERATE
# A runner's folder may not grow past this (the Linux limit, 32 GiB, is per file; Windows has no such limit, so the size is polled).
DISK_LIMIT_BYTES = 32 * 1024**3
DISK_POLL_SECONDS = 2.0
MIN_FREE_BYTES = 2 * 1024**3  # the run is ended when its volume has less free space than this

_lock = threading.Lock()  # one change of the window station's access list at a time
_api = None


class WindowsSandboxError(RuntimeError):
    """Something the boundary needs could not be set up; the caller refuses the run."""


# --- the Win32 surface --------------------------------------------------------------------------------------------------------


class _SidAndAttributes(ctypes.Structure):
    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wt.DWORD)]


class _SecurityCapabilities(ctypes.Structure):
    _fields_ = [
        ("AppContainerSid", ctypes.c_void_p), ("Capabilities", ctypes.c_void_p), ("CapabilityCount", wt.DWORD), ("Reserved", wt.DWORD),
    ]


class _StartupInfo(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD), ("lpReserved", wt.LPWSTR), ("lpDesktop", wt.LPWSTR), ("lpTitle", wt.LPWSTR),
        ("dwX", wt.DWORD), ("dwY", wt.DWORD), ("dwXSize", wt.DWORD), ("dwYSize", wt.DWORD),
        ("dwXCountChars", wt.DWORD), ("dwYCountChars", wt.DWORD), ("dwFillAttribute", wt.DWORD), ("dwFlags", wt.DWORD),
        ("wShowWindow", wt.WORD), ("cbReserved2", wt.WORD), ("lpReserved2", ctypes.c_void_p),
        ("hStdInput", wt.HANDLE), ("hStdOutput", wt.HANDLE), ("hStdError", wt.HANDLE),
    ]


class _StartupInfoEx(ctypes.Structure):
    _fields_ = [("StartupInfo", _StartupInfo), ("lpAttributeList", ctypes.c_void_p)]


class _ProcessInformation(ctypes.Structure):
    _fields_ = [("hProcess", wt.HANDLE), ("hThread", wt.HANDLE), ("dwProcessId", wt.DWORD), ("dwThreadId", wt.DWORD)]


class _Trustee(ctypes.Structure):
    _fields_ = [
        ("pMultipleTrustee", ctypes.c_void_p), ("MultipleTrusteeOperation", wt.DWORD), ("TrusteeForm", wt.DWORD),
        ("TrusteeType", wt.DWORD), ("ptstrName", ctypes.c_void_p),
    ]


class _ExplicitAccess(ctypes.Structure):
    _fields_ = [("grfAccessPermissions", wt.DWORD), ("grfAccessMode", wt.DWORD), ("grfInheritance", wt.DWORD), ("Trustee", _Trustee)]


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
    )]


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong), ("LimitFlags", wt.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wt.DWORD),
        ("Affinity", ctypes.c_size_t), ("PriorityClass", wt.DWORD), ("SchedulingClass", wt.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits), ("IoInfo", _IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _BasicAccounting(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_longlong), ("TotalKernelTime", ctypes.c_longlong), ("ThisPeriodTotalUserTime", ctypes.c_longlong),
        ("ThisPeriodTotalKernelTime", ctypes.c_longlong), ("TotalPageFaultCount", wt.DWORD), ("TotalProcesses", wt.DWORD),
        ("ActiveProcesses", wt.DWORD), ("TotalTerminatedProcesses", wt.DWORD),
    ]


def _bind(dll, name: str, restype, *argtypes):
    function = getattr(dll, name)
    function.restype = restype
    function.argtypes = list(argtypes)
    return function


class _Api:
    """The Win32 functions this module calls, with explicit signatures (64-bit pointers must not be truncated)."""

    def __init__(self) -> None:
        ptr, wide, dword = ctypes.c_void_p, wt.LPCWSTR, wt.DWORD
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
        userenv = ctypes.WinDLL("userenv", use_last_error=True)
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernelbase = ctypes.WinDLL("kernelbase", use_last_error=True)
        self.CreateAppContainerProfile = _bind(userenv, "CreateAppContainerProfile", ctypes.c_long, wide, wide, wide, ptr, dword, ctypes.POINTER(ptr))
        self.DeleteAppContainerProfile = _bind(userenv, "DeleteAppContainerProfile", ctypes.c_long, wide)
        self.DeriveAppContainerSidFromAppContainerName = _bind(
            userenv, "DeriveAppContainerSidFromAppContainerName", ctypes.c_long, wide, ctypes.POINTER(ptr)
        )
        self.DeriveCapabilitySidsFromName = _bind(
            kernelbase, "DeriveCapabilitySidsFromName", wt.BOOL, wide, ctypes.POINTER(ptr), ctypes.POINTER(dword), ctypes.POINTER(ptr), ctypes.POINTER(dword)
        )
        self.FreeSid = _bind(advapi32, "FreeSid", ptr, ptr)
        self.LocalFree = _bind(kernel32, "LocalFree", ptr, ptr)
        self.GetLengthSid = _bind(advapi32, "GetLengthSid", dword, ptr)
        self.ConvertSidToStringSidW = _bind(advapi32, "ConvertSidToStringSidW", wt.BOOL, ptr, ctypes.POINTER(ctypes.c_wchar_p))
        self.GetNamedSecurityInfoW = _bind(
            advapi32, "GetNamedSecurityInfoW", dword, wide, dword, dword, ctypes.POINTER(ptr), ctypes.POINTER(ptr), ctypes.POINTER(ptr), ctypes.POINTER(ptr),
            ctypes.POINTER(ptr),
        )
        self.SetNamedSecurityInfoW = _bind(advapi32, "SetNamedSecurityInfoW", dword, wide, dword, dword, ptr, ptr, ptr, ptr)
        self.SetEntriesInAclW = _bind(advapi32, "SetEntriesInAclW", dword, dword, ctypes.POINTER(_ExplicitAccess), ptr, ctypes.POINTER(ptr))
        self.GetSecurityDescriptorDacl = _bind(
            advapi32, "GetSecurityDescriptorDacl", wt.BOOL, ptr, ctypes.POINTER(wt.BOOL), ctypes.POINTER(ptr), ctypes.POINTER(wt.BOOL)
        )
        self.InitializeSecurityDescriptor = _bind(advapi32, "InitializeSecurityDescriptor", wt.BOOL, ptr, dword)
        self.SetSecurityDescriptorDacl = _bind(advapi32, "SetSecurityDescriptorDacl", wt.BOOL, ptr, wt.BOOL, ptr, wt.BOOL)
        self.GetProcessWindowStation = _bind(user32, "GetProcessWindowStation", wt.HANDLE)
        self.GetThreadDesktop = _bind(user32, "GetThreadDesktop", wt.HANDLE, dword)
        self.GetUserObjectInformationW = _bind(
            user32, "GetUserObjectInformationW", wt.BOOL, wt.HANDLE, ctypes.c_int, ptr, dword, ctypes.POINTER(dword)
        )
        self.OpenWindowStationW = _bind(user32, "OpenWindowStationW", wt.HANDLE, wide, wt.BOOL, dword)
        self.OpenDesktopW = _bind(user32, "OpenDesktopW", wt.HANDLE, wide, dword, wt.BOOL, dword)
        self.CloseWindowStation = _bind(user32, "CloseWindowStation", wt.BOOL, wt.HANDLE)
        self.CloseDesktop = _bind(user32, "CloseDesktop", wt.BOOL, wt.HANDLE)
        self.GetUserObjectSecurity = _bind(user32, "GetUserObjectSecurity", wt.BOOL, wt.HANDLE, ctypes.POINTER(dword), ptr, dword, ctypes.POINTER(dword))
        self.SetUserObjectSecurity = _bind(user32, "SetUserObjectSecurity", wt.BOOL, wt.HANDLE, ctypes.POINTER(dword), ptr)
        self.GetCurrentThreadId = _bind(kernel32, "GetCurrentThreadId", dword)
        self.InitializeProcThreadAttributeList = _bind(
            kernel32, "InitializeProcThreadAttributeList", wt.BOOL, ptr, dword, dword, ctypes.POINTER(ctypes.c_size_t)
        )
        self.UpdateProcThreadAttribute = _bind(
            kernel32, "UpdateProcThreadAttribute", wt.BOOL, ptr, dword, ctypes.c_size_t, ptr, ctypes.c_size_t, ptr, ptr
        )
        self.DeleteProcThreadAttributeList = _bind(kernel32, "DeleteProcThreadAttributeList", None, ptr)
        self.CreateProcessW = _bind(
            kernel32, "CreateProcessW", wt.BOOL, wide, wt.LPWSTR, ptr, ptr, wt.BOOL, dword, ptr, wide, ctypes.POINTER(_StartupInfoEx),
            ctypes.POINTER(_ProcessInformation),
        )
        self.ResumeThread = _bind(kernel32, "ResumeThread", dword, wt.HANDLE)
        self.CloseHandle = _bind(kernel32, "CloseHandle", wt.BOOL, wt.HANDLE)
        self.CreateJobObjectW = _bind(kernel32, "CreateJobObjectW", wt.HANDLE, ptr, wide)
        self.SetInformationJobObject = _bind(kernel32, "SetInformationJobObject", wt.BOOL, wt.HANDLE, ctypes.c_int, ptr, dword)
        self.QueryInformationJobObject = _bind(
            kernel32, "QueryInformationJobObject", wt.BOOL, wt.HANDLE, ctypes.c_int, ptr, dword, ctypes.POINTER(dword)
        )
        self.AssignProcessToJobObject = _bind(kernel32, "AssignProcessToJobObject", wt.BOOL, wt.HANDLE, wt.HANDLE)
        self.TerminateJobObject = _bind(kernel32, "TerminateJobObject", wt.BOOL, wt.HANDLE, wt.UINT)
        self.TerminateProcess = _bind(kernel32, "TerminateProcess", wt.BOOL, wt.HANDLE, wt.UINT)
        self.WaitForSingleObject = _bind(kernel32, "WaitForSingleObject", dword, wt.HANDLE, dword)
        self.GetExitCodeProcess = _bind(kernel32, "GetExitCodeProcess", wt.BOOL, wt.HANDLE, ctypes.POINTER(dword))
        self.SetHandleInformation = _bind(kernel32, "SetHandleInformation", wt.BOOL, wt.HANDLE, dword, dword)


def api() -> _Api:
    """The loaded functions; raises ``WindowsSandboxError`` when the APIs of an AppContainer are not there (an old Windows)."""
    global _api
    if _api is None:
        try:
            _api = _Api()
        except (OSError, AttributeError) as exc:
            raise WindowsSandboxError(f"the AppContainer functions are not available: {type(exc).__name__}") from exc
    return _api


def _check_hresult(result: int, what: str) -> None:
    if result != 0:
        raise WindowsSandboxError(f"{what} failed (0x{result & 0xFFFFFFFF:08X})")


def _check_win32(result: int, what: str) -> None:
    if result != 0:
        raise WindowsSandboxError(f"{what} failed (Win32 error {result})")


# --- SIDs ---------------------------------------------------------------------------------------------------------------------


def profile_name(run_id: str) -> str:
    return PROFILE_PREFIX + hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:16]


class _Sid:
    """A SID kept as bytes so it outlives the buffer Windows allocated it in."""

    def __init__(self, pointer: int) -> None:
        length = api().GetLengthSid(pointer)
        self.raw = ctypes.string_at(pointer, length)
        self._buffer = ctypes.create_string_buffer(self.raw, length)

    @property
    def pointer(self) -> int:
        return ctypes.addressof(self._buffer)

    def __str__(self) -> str:
        text = ctypes.c_wchar_p()
        if not api().ConvertSidToStringSidW(self.pointer, ctypes.byref(text)):
            raise WindowsSandboxError("a SID could not be written as text")
        try:
            return str(text.value)
        finally:
            api().LocalFree(ctypes.cast(text, ctypes.c_void_p))


def capability_sid() -> _Sid:
    """The SID of ``cvfoundryTrainingRunner``: the same on every machine, derived from the name."""
    groups, group_count, sids, count = ctypes.c_void_p(), wt.DWORD(), ctypes.c_void_p(), wt.DWORD()
    if not api().DeriveCapabilitySidsFromName(CAPABILITY_NAME, ctypes.byref(groups), ctypes.byref(group_count), ctypes.byref(sids), ctypes.byref(count)) or count.value < 1:
        raise WindowsSandboxError("the runner capability could not be derived")
    try:
        first = ctypes.c_void_p.from_address(sids.value).value
        return _Sid(first)
    finally:
        for array, number in ((groups, group_count), (sids, count)):
            for index in range(number.value):
                api().LocalFree(ctypes.c_void_p.from_address(array.value + index * ctypes.sizeof(ctypes.c_void_p)).value)
        api().LocalFree(groups)
        api().LocalFree(sids)


def _derive_container_sid(name: str) -> _Sid:
    pointer = ctypes.c_void_p()
    _check_hresult(api().DeriveAppContainerSidFromAppContainerName(name, ctypes.byref(pointer)), "deriving the container's SID")
    try:
        return _Sid(pointer.value)
    finally:
        api().FreeSid(pointer)


def create_profile(name: str) -> _Sid:
    """Create the AppContainer profile ``name`` (a leftover of the same name is removed first) and return its SID."""
    api().DeleteAppContainerProfile(name)  # a profile left by a crashed run of the same id; the result is of no interest
    pointer = ctypes.c_void_p()
    _check_hresult(
        api().CreateAppContainerProfile(name, name, "CV Foundry training runner (one run)", None, 0, ctypes.byref(pointer)),
        "creating the container profile",
    )
    try:
        return _Sid(pointer.value)
    finally:
        api().FreeSid(pointer)


def delete_profile(name: str) -> bool:
    return api().DeleteAppContainerProfile(name) == 0


# --- access lists -------------------------------------------------------------------------------------------------------------

ACCESS_GRANT, ACCESS_REVOKE = 1, 4


def _entry(sid: _Sid, mask: int, mode: int, inheritance: int) -> _ExplicitAccess:
    entry = _ExplicitAccess()
    entry.grfAccessPermissions = mask
    entry.grfAccessMode = mode
    entry.grfInheritance = inheritance
    entry.Trustee.TrusteeForm = 0  # TRUSTEE_IS_SID
    entry.Trustee.TrusteeType = 0  # TRUSTEE_IS_UNKNOWN
    entry.Trustee.ptstrName = sid.pointer
    return entry


def _merge(entry: _ExplicitAccess, old_acl) -> ctypes.c_void_p:
    new_acl = ctypes.c_void_p()
    _check_win32(api().SetEntriesInAclW(1, ctypes.byref(entry), old_acl, ctypes.byref(new_acl)), "building an access list")
    return new_acl


def grant_folder(path: Path | str, sid: _Sid, mask: int, mode: int = ACCESS_GRANT) -> None:
    """Add (or, with ``ACCESS_REVOKE``, remove) an inheritable entry for ``sid`` on a folder; the other entries are kept."""
    old_acl, descriptor = ctypes.c_void_p(), ctypes.c_void_p()
    _check_win32(
        api().GetNamedSecurityInfoW(str(path), 1, 4, None, None, ctypes.byref(old_acl), None, ctypes.byref(descriptor)),  # FILE, DACL
        "reading a folder's access list",
    )
    new_acl = ctypes.c_void_p()
    try:
        new_acl = _merge(_entry(sid, mask, mode, INHERIT_BOTH), old_acl)
        _check_win32(api().SetNamedSecurityInfoW(str(path), 1, 4, None, None, new_acl, None), "changing a folder's access list")
    finally:
        api().LocalFree(new_acl)
        api().LocalFree(descriptor)


def _change_user_object(handle, sid: _Sid, mask: int, mode: int) -> None:
    """Add or remove ``sid``'s entry in the access list of a window station or desktop."""
    info = wt.DWORD(4)  # DACL_SECURITY_INFORMATION
    needed = wt.DWORD()
    api().GetUserObjectSecurity(handle, ctypes.byref(info), None, 0, ctypes.byref(needed))
    descriptor = ctypes.create_string_buffer(max(needed.value, 1))
    if not api().GetUserObjectSecurity(handle, ctypes.byref(info), descriptor, len(descriptor), ctypes.byref(needed)):
        raise WindowsSandboxError(f"reading an access list failed (Win32 error {ctypes.get_last_error()})")
    present, defaulted, old_acl = wt.BOOL(), wt.BOOL(), ctypes.c_void_p()
    if not api().GetSecurityDescriptorDacl(descriptor, ctypes.byref(present), ctypes.byref(old_acl), ctypes.byref(defaulted)):
        raise WindowsSandboxError("reading an access list failed")
    if not present.value or not old_acl.value:
        return  # no list, or a null one: open to everyone already
    new_acl = _merge(_entry(sid, mask, mode, 0), old_acl)
    try:
        absolute = ctypes.create_string_buffer(64)
        if not (api().InitializeSecurityDescriptor(absolute, 1) and api().SetSecurityDescriptorDacl(absolute, True, new_acl, False)):
            raise WindowsSandboxError("building an access list failed")
        if not api().SetUserObjectSecurity(handle, ctypes.byref(info), absolute):
            raise WindowsSandboxError(f"changing an access list failed (Win32 error {ctypes.get_last_error()})")
    finally:
        api().LocalFree(new_acl)


def _object_name(handle) -> str:
    buffer = ctypes.create_unicode_buffer(256)
    needed = wt.DWORD()
    if not api().GetUserObjectInformationW(handle, 2, buffer, ctypes.sizeof(buffer), ctypes.byref(needed)):  # UOI_NAME
        raise WindowsSandboxError("a window station or desktop has no name")
    return buffer.value


def set_desktop_access(sid: _Sid, allow: bool) -> None:
    """Let the container use this process's window station and desktop (``allow``) or take that away again."""
    mode = ACCESS_GRANT if allow else ACCESS_REVOKE
    with _lock:
        station = api().GetProcessWindowStation()
        desktop = api().GetThreadDesktop(api().GetCurrentThreadId())
        if not station or not desktop:
            raise WindowsSandboxError("this process has no window station")
        station_name, desktop_name = _object_name(station), _object_name(desktop)
        failure = None
        for opener, closer, args, mask in (
            (api().OpenWindowStationW, api().CloseWindowStation, (station_name, False, 0x60000), WINSTA_MASK),
            (api().OpenDesktopW, api().CloseDesktop, (desktop_name, 0, False, 0x60000), DESKTOP_MASK),  # READ_CONTROL | WRITE_DAC
        ):
            handle = opener(*args)
            if not handle:
                failure = failure or WindowsSandboxError(f"opening the window station failed (Win32 error {ctypes.get_last_error()})")
                continue
            try:
                _change_user_object(handle, sid, mask, mode)
            except WindowsSandboxError as exc:
                failure = failure or exc
            finally:
                closer(handle)
        if failure is not None:
            raise failure


# --- one run's boundary -------------------------------------------------------------------------------------------------------


class RunBoundary:
    """The AppContainer of one run: its profile, the access to its folders and to the window station. ``close()`` undoes all of it."""

    def __init__(self, run_id: str) -> None:
        self.name = profile_name(run_id)
        self.sid: _Sid | None = None
        self._desktop = False
        try:
            self.sid = create_profile(self.name)
            self._desktop = True  # set first: a half-made grant must still be revoked by close()
            set_desktop_access(self.sid, True)
        except BaseException:
            self.close()
            raise

    def grant_read(self, folder: Path | str) -> None:
        grant_folder(folder, self.sid, READ_EXECUTE)

    def grant_modify(self, folder: Path | str) -> None:
        grant_folder(folder, self.sid, MODIFY)

    def close(self) -> bool:
        """Remove the window-station access and the profile. Safe to call twice. False when something could not be removed."""
        clean = True
        if self.sid is not None and self._desktop:
            try:
                set_desktop_access(self.sid, False)
            except Exception as exc:  # noqa: BLE001 - keep going: the profile must still go
                print(f"[sandbox] could not remove window station access: {exc}", flush=True)
                clean = False
            self._desktop = False
        if not delete_profile(self.name) and self.sid is not None:
            clean = clean and not _profile_exists(self.name)
        self.sid = None
        return clean


def _profile_exists(name: str) -> bool:
    try:
        return _find_mapping(name) is not None
    except OSError:
        return False


MAPPINGS_KEY = r"Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppContainer\Mappings"


def _mappings() -> list[tuple[str, str]]:
    """(SID text, name) of every AppContainer profile of this account."""
    import winreg

    found = []
    try:
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, MAPPINGS_KEY)
    except OSError:
        return found
    with key:
        for index in range(winreg.QueryInfoKey(key)[0]):
            sid_text = winreg.EnumKey(key, index)
            try:
                with winreg.OpenKey(key, sid_text) as sub:
                    # The moniker is stored in lower case; the display name is what ``create_profile`` was given.
                    found.append((sid_text, str(winreg.QueryValueEx(sub, "DisplayName")[0])))
            except OSError:
                continue
    return found


def _find_mapping(name: str) -> str | None:
    return next((sid for sid, moniker in _mappings() if moniker.lower() == name.lower()), None)


def remove_leftovers() -> int:
    """Delete the profiles of runs a crashed worker never closed (names with our prefix) and their window-station entries.

    Called when the worker starts. A training worker is the only user of these names on a machine, so none of them is live.
    """
    removed = 0
    for sid_text, moniker in _mappings():
        if not moniker.startswith(PROFILE_PREFIX):
            continue
        try:
            boundary_sid = _derive_container_sid(moniker)
            set_desktop_access(boundary_sid, False)
        except WindowsSandboxError:
            pass
        if delete_profile(moniker):
            removed += 1
    return removed


# --- starting the runner ------------------------------------------------------------------------------------------------------

CREATE_SUSPENDED = 0x4
CREATE_UNICODE_ENVIRONMENT = 0x400
EXTENDED_STARTUPINFO_PRESENT = 0x80000
CREATE_NO_WINDOW = 0x08000000
PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x20002
PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES = 0x20009
STARTF_USESTDHANDLES = 0x100
HANDLE_FLAG_INHERIT = 1
WAIT_TIMEOUT = 0x102


def _job() -> int:
    """A job object that kills everything in it when it closes or is terminated, and allows 64 processes, no breakaway."""
    job = api().CreateJobObjectW(None, None)
    if not job:
        raise WindowsSandboxError(f"creating the job failed (Win32 error {ctypes.get_last_error()})")
    limits = _ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = 0x2000 | 0x8  # KILL_ON_JOB_CLOSE | ACTIVE_PROCESS
    limits.BasicLimitInformation.ActiveProcessLimit = ACTIVE_PROCESS_LIMIT
    if not api().SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):  # ExtendedLimitInformation
        error = ctypes.get_last_error()
        api().CloseHandle(job)
        raise WindowsSandboxError(f"limiting the job failed (Win32 error {error})")
    ui = ctypes.c_uint(0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80)  # HANDLES DESKTOP DISPLAYSETTINGS EXITWINDOWS GLOBALATOMS SYSTEMPARAMETERS READCLIPBOARD WRITECLIPBOARD
    if not api().SetInformationJobObject(job, 4, ctypes.byref(ui), ctypes.sizeof(ui)):  # BasicUIRestrictions
        error = ctypes.get_last_error()
        api().CloseHandle(job)
        raise WindowsSandboxError(f"limiting the job's window access failed (Win32 error {error})")
    return job


def _environment_block(env: Mapping[str, str], extra: Mapping[str, str]) -> ctypes.Array:
    merged = {**extra, **env}
    for name in ("SystemRoot", "windir"):  # python cannot start without them
        if name.lower() not in {key.lower() for key in merged} and os.environ.get(name):
            merged[name] = os.environ[name]
    text = "".join(f"{key}={value}\0" for key, value in sorted(merged.items(), key=lambda item: item[0].upper())) + "\0"
    return ctypes.create_unicode_buffer(text, len(text))


def _inheritable(handle: int) -> None:
    if not api().SetHandleInformation(handle, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT):
        raise WindowsSandboxError(f"marking a handle for the runner failed (Win32 error {ctypes.get_last_error()})")


class WindowsProcess:
    """A runner in an AppContainer, in a job of its own. Has what the handler uses of ``subprocess.Popen``, plus ``stop()``."""

    def __init__(self, process_handle: int, pid: int, job: int, files: list, watch: Path | None = None) -> None:
        self._process = process_handle
        self._job = job
        self._guard = threading.Lock()
        self._done = threading.Event()
        self.disk_limit_exceeded = False
        self._files = files  # the runner's stdin; kept open until the run ends
        self.pid = pid
        self.group_clean: bool | None = None
        self.mode = MODE
        if watch is not None:  # last: the watcher reads the fields above
            threading.Thread(target=self._watch_disk, args=(Path(watch),), name="runner-disk-cap", daemon=True).start()

    @property
    def returncode(self) -> int | None:
        return self.poll()

    def poll(self) -> int | None:
        if self._process is None:
            return self._exit
        if api().WaitForSingleObject(self._process, 0) == WAIT_TIMEOUT:
            return None
        code = wt.DWORD()
        api().GetExitCodeProcess(self._process, ctypes.byref(code))
        self._exit = int(code.value)
        return self._exit

    _exit: int | None = None

    def wait(self, timeout: float | None = None) -> int:
        if self._process is not None:
            millis = 0xFFFFFFFF if timeout is None else int(timeout * 1000)
            if api().WaitForSingleObject(self._process, millis) == WAIT_TIMEOUT:
                raise subprocess.TimeoutExpired("runner", timeout)
        return self.poll()  # type: ignore[return-value]

    def wait_applied(self, timeout: float = 10.0, should_stop=None):
        """The boundary is in force before the runner's first instruction (it starts suspended, inside the container and the job)."""
        from training_worker.sandbox import SandboxReport

        return SandboxReport(True, net="no-network-capability", mode=MODE)

    def _watch_disk(self, folder: Path) -> None:
        """End the run when its folder holds more than ``DISK_LIMIT_BYTES``, or the volume is nearly full (a file's other data streams are
        not counted in the folder's size, so the free space is the backstop). Any failure of the watcher ends the run: the cap fails closed."""
        try:
            while not self._done.wait(DISK_POLL_SECONDS):
                too_big = _folder_size(folder, DISK_LIMIT_BYTES) > DISK_LIMIT_BYTES
                too_full = shutil.disk_usage(folder).free < MIN_FREE_BYTES
                if too_big or too_full:
                    break
            else:
                return
            reason = f"wrote more than {DISK_LIMIT_BYTES} bytes" if too_big else "left too little free space on the disk"
        except Exception as exc:  # noqa: BLE001
            reason = f"could not be watched ({exc})"
        self.disk_limit_exceeded = True
        print(f"[sandbox] runner {self.pid} {reason}; ending it", flush=True)
        with self._guard:
            if self._job:
                api().TerminateJobObject(self._job, 1)

    def _active(self) -> int:
        info = _BasicAccounting()
        got = wt.DWORD()
        if not self._job or not api().QueryInformationJobObject(self._job, 1, ctypes.byref(info), ctypes.sizeof(info), ctypes.byref(got)):
            return 0
        return int(info.ActiveProcesses)

    def stop(self) -> bool:
        """End the runner and everything it started (the job), and check none is left. Safe to call twice."""
        if self._job:
            api().TerminateJobObject(self._job, 1)
        if self._process is not None and api().WaitForSingleObject(self._process, 15000) == WAIT_TIMEOUT:
            api().TerminateProcess(self._process, 1)
        deadline = time.monotonic() + GROUP_GONE_SECONDS
        while self._active() and time.monotonic() < deadline:
            if self._job:
                api().TerminateJobObject(self._job, 1)  # again: a process made in the race window is in the job too
            time.sleep(0.05)
        clean = self._active() == 0 and self.poll() is not None
        self.group_clean = clean if self.group_clean is None else (self.group_clean and clean)  # a failure stays reported
        if not clean:
            print(f"[sandbox] could not end all processes of runner {self.pid}", flush=True)
        self._release()
        return bool(self.group_clean)

    def _release(self) -> None:
        self._done.set()
        with self._guard:
            self._release_handles()

    def _release_handles(self) -> None:
        if self._process is not None:
            self.poll()
            api().CloseHandle(self._process)
            self._process = None
        if self._job:
            api().CloseHandle(self._job)  # kill-on-close: whatever is still in the job dies here
            self._job = None
        for stream in self._files:
            stream.close()
        self._files = []


def _folder_size(folder: Path, stop_after: int) -> int:
    """Bytes of the regular files under ``folder`` (links and junctions are not followed); stops counting past ``stop_after``."""
    total = 0
    pending = [str(folder)]
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if not (entry.stat(follow_symlinks=False).st_file_attributes & 0x400):  # not a reparse point (junction)
                                pending.append(entry.path)
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
        if total > stop_after:
            break
    return total


def start(
    boundary: RunBoundary,
    argv: Sequence[str],
    env: Mapping[str, str],
    cwd: str | Path,
    output=None,
    local_app_data: str | Path | None = None,
) -> WindowsProcess:
    """Start ``argv`` in the run's AppContainer, suspended, put it in its own job, then let it run."""
    if boundary.sid is None:
        raise WindowsSandboxError("the run's container is closed")
    program = argv[0] if os.path.isabs(argv[0]) else shutil.which(argv[0], path=env.get("PATH") or os.environ.get("PATH"))
    if not program or not os.path.isfile(program):
        raise WindowsSandboxError("the runner's program was not found")
    command = ctypes.create_unicode_buffer(subprocess.list2cmdline([program, *argv[1:]]))
    capability = capability_sid()
    caps = (_SidAndAttributes * 1)()
    caps[0].Sid = capability.pointer
    caps[0].Attributes = 4  # SE_GROUP_ENABLED
    security = _SecurityCapabilities()
    security.AppContainerSid = boundary.sid.pointer
    security.Capabilities = ctypes.addressof(caps)
    security.CapabilityCount = 1
    # LOCALAPPDATA must exist or Windows refuses the launch with ERROR_ENVVAR_NOT_FOUND (203; the spike).
    block = _environment_block(env, {"LOCALAPPDATA": str(local_app_data or Path(cwd) / "home")})

    import msvcrt

    stdin = open(os.devnull, "rb")  # noqa: SIM115 - kept open for the run
    files = [stdin]
    sink = open(os.devnull, "wb") if output is None else None  # noqa: SIM115
    if sink is not None:
        files.append(sink)
    stdout_handle = msvcrt.get_osfhandle((output or sink).fileno())
    stdin_handle = msvcrt.get_osfhandle(stdin.fileno())
    job = process = thread = None
    attributes = None
    try:
        # Only these two handles are inherited: the handle list stops every other inheritable handle of the worker from leaking.
        _inheritable(stdout_handle)
        _inheritable(stdin_handle)
        handles = (wt.HANDLE * 2)(stdin_handle, stdout_handle)
        size = ctypes.c_size_t()
        api().InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(size))
        attributes = ctypes.create_string_buffer(size.value)
        if not api().InitializeProcThreadAttributeList(attributes, 2, 0, ctypes.byref(size)):
            raise WindowsSandboxError(f"preparing the launch failed (Win32 error {ctypes.get_last_error()})")
        if not api().UpdateProcThreadAttribute(
            attributes, 0, PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, ctypes.addressof(security), ctypes.sizeof(security), None, None
        ) or not api().UpdateProcThreadAttribute(
            attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, ctypes.addressof(handles), ctypes.sizeof(handles), None, None
        ):
            raise WindowsSandboxError(f"preparing the launch failed (Win32 error {ctypes.get_last_error()})")
        startup = _StartupInfoEx()
        startup.StartupInfo.cb = ctypes.sizeof(startup)
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES
        startup.StartupInfo.hStdInput = stdin_handle
        startup.StartupInfo.hStdOutput = stdout_handle
        startup.StartupInfo.hStdError = stdout_handle
        startup.lpAttributeList = ctypes.addressof(attributes)
        info = _ProcessInformation()
        flags = EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW | CREATE_SUSPENDED
        if not api().CreateProcessW(
            program, command, None, None, True, flags, ctypes.addressof(block), str(cwd), ctypes.byref(startup), ctypes.byref(info)
        ):
            raise WindowsSandboxError(f"starting the runner failed (Win32 error {ctypes.get_last_error()})")
        process, thread = info.hProcess, info.hThread
        job = _job()
        if not api().AssignProcessToJobObject(job, process):
            raise WindowsSandboxError(f"putting the runner in its job failed (Win32 error {ctypes.get_last_error()})")
        if api().ResumeThread(thread) == 0xFFFFFFFF:
            raise WindowsSandboxError("starting the runner's thread failed")
        api().CloseHandle(thread)
        thread = None
        return WindowsProcess(process, info.dwProcessId, job, files, watch=cwd)
    except BaseException:
        if process is not None:
            api().TerminateProcess(process, 1)
            api().CloseHandle(process)
        if thread is not None:
            api().CloseHandle(thread)
        if job:
            api().CloseHandle(job)
        for stream in files:
            stream.close()
        raise
    finally:
        if attributes is not None:
            api().DeleteProcThreadAttributeList(attributes)


# --- availability -------------------------------------------------------------------------------------------------------------

_selftest: str | None | bool = False  # False: not run yet; None: it passed; a string: why it failed


def unavailable_reason() -> str | None:
    """None when a trivial process can start in an AppContainer here (run once per worker); else a plain reason."""
    global _selftest
    if _selftest is not False:
        return _selftest  # type: ignore[return-value]
    reason: str | None = None
    boundary = None
    try:
        api()
        boundary = RunBoundary("selftest-" + str(os.getpid()))
        shell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "cmd.exe"
        process = start(boundary, [str(shell), "/c", "exit 0"], {"SystemRoot": os.environ.get("SystemRoot", "")}, Path(os.environ.get("SystemRoot", "C:\\")))
        try:
            if process.wait(20) != 0:
                reason = "a test process did not run in an AppContainer"
        finally:
            process.stop()
    except (WindowsSandboxError, OSError, subprocess.TimeoutExpired) as exc:
        reason = str(exc) or type(exc).__name__
    finally:
        if boundary is not None:
            boundary.close()
    _selftest = reason
    return reason
