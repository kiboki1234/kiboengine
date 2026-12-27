"""Read-only Windows device-aligned reads for raw expert weights."""

import ctypes
import mmap
from ctypes import wintypes
from pathlib import Path

ALIGNMENT = 4096


def aligned(size):
    return (size + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


class DirectRead:
    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        if not self.path.is_file():
            raise ValueError("Expected an ordinary file")
        self.limit = self.path.stat().st_size
        self.total = 0
        lib = ctypes.WinDLL("kernel32", use_last_error=True)

        def function(name, args, result=wintypes.BOOL):
            fn = getattr(lib, name)
            fn.argtypes = args
            fn.restype = result
            return fn

        H, D, P = wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p
        self._close = function("CloseHandle", [H])
        self.seek = function("SetFilePointerEx", [H, ctypes.c_longlong, P, D])
        self.read = function("ReadFile", [H, P, D, ctypes.POINTER(D), P])
        create = function("CreateFileW", [wintypes.LPCWSTR, D, D, P, D, D, H], H)
        # GENERIC_READ | FILE_SHARE_READ | OPEN_EXISTING | FILE_FLAG_NO_BUFFERING
        self.handle = create(str(self.path), 0x80000000, 1, None, 3, 0x20000000, None)
        if self.handle == H(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.handle is not None:
            handle, self.handle = self.handle, None
            if not self._close(handle):
                raise ctypes.WinError(ctypes.get_last_error())

    def fetch(self, offset, size):
        n = aligned(size)
        if not 0 < size <= 64 * 2**20:
            raise ValueError("Invalid aligned request")
        with mmap.mmap(-1, n) as buf:
            self.read_into(offset, size, buf)
            return buf[:size]

    def read_into(self, offset, size, buf):
        if self.handle is None:
            raise ValueError("I/O on closed file")
        n = aligned(size)
        if offset < 0 or offset % ALIGNMENT or not 0 < size <= 64 * 2**20 or offset + n > self.limit:
            raise ValueError("Invalid aligned request")
        view = memoryview(buf).cast("B")
        if len(view) < n or view.readonly:
            raise ValueError("Insufficient writable capacity")
        pin = ctypes.c_char.from_buffer(view)
        ptr = ctypes.addressof(pin)
        if ptr % ALIGNMENT:
            raise ValueError("Unaligned destination")
        got = wintypes.DWORD()
        if not self.seek(self.handle, offset, None, 0):
            raise ctypes.WinError(ctypes.get_last_error())
        if not self.read(self.handle, ptr, n, ctypes.byref(got), None):
            raise ctypes.WinError(ctypes.get_last_error())
        if got.value != n:
            raise IOError("Short read")
        self.total += n
