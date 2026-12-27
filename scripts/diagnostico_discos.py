"""Busca por qué un SSD no llega a la velocidad anunciada. Solo Windows, sin permisos de administrador.

No cambia ningún ajuste. Escribe un archivo temporal en cada disco, lo lee y lo borra.
"""

import ctypes as c
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import threading
import time
from ctypes import wintypes as w
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIB = 1 << 20
k = c.WinDLL("kernel32", use_last_error=True)
k.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
k.CreateFileW.restype = w.HANDLE
k.VirtualAlloc.argtypes, k.VirtualAlloc.restype = [w.LPVOID, c.c_size_t, w.DWORD, w.DWORD], w.LPVOID
k.VirtualFree.argtypes = [w.LPVOID, c.c_size_t, w.DWORD]
k.ReadFile.argtypes = [w.HANDLE, w.LPVOID, w.DWORD, w.LPDWORD, w.LPVOID]
k.SetFilePointerEx.argtypes = [w.HANDLE, c.c_longlong, w.LPVOID, w.DWORD]
k.CloseHandle.argtypes = [w.HANDLE]
k.DeviceIoControl.argtypes = [w.HANDLE, w.DWORD, w.LPVOID, w.DWORD, w.LPVOID, w.DWORD, w.LPDWORD, w.LPVOID]
OUT = {}


def note(name, value):
    OUT[name] = value
    print(f"{name}: {value}", flush=True)


def shell(command):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, timeout=90)
    return r.stdout.decode("utf-8", "replace").strip()


def read(paths, block, threads, seconds=3.0, order="azar"):
    """GB/s de cada archivo, leídos a la vez, sin pasar por la memoria caché de Windows."""
    stop, totals, errors = time.perf_counter() + 0.4 + seconds, [0] * len(paths), []
    begin = stop - seconds

    def work(which, path, me):
        h = k.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x20000000, None)
        if h == w.HANDLE(-1).value:
            errors.append(c.get_last_error())
            return
        size, buffer, got = os.path.getsize(path) // block, k.VirtualAlloc(None, block, 0x3000, 4), w.DWORD()
        dice, i = random.Random(me * 7919 + which), me
        while (now := time.perf_counter()) < stop:
            at = dice.randrange(size) if order == "azar" else i % size
            i += threads
            k.SetFilePointerEx(h, at * block, None, 0)
            if not k.ReadFile(h, buffer, block, c.byref(got), None):
                errors.append(c.get_last_error())
                break
            if now >= begin:
                totals[which] += got.value
        k.VirtualFree(buffer, 0, 0x8000)
        k.CloseHandle(h)

    crew = [threading.Thread(target=work, args=(n, p, t)) for n, p in enumerate(paths) for t in range(threads)]
    [t.start() for t in crew]
    [t.join() for t in crew]
    if errors:
        return [f"error {errors[0]}"] * len(paths)
    return [round(t / seconds / 1e9, 2) for t in totals]


def extents(path):
    """Número de fragmentos del archivo en el disco."""
    h = k.CreateFileW(str(path), 0x80, 7, None, 3, 0, None)
    if h == w.HANDLE(-1).value:
        return None
    vcn, count, out, used = 0, 0, c.create_string_buffer(65536), w.DWORD()
    while True:
        start = c.c_longlong(vcn)
        ok = k.DeviceIoControl(h, 0x90073, c.byref(start), 8, out, len(out), c.byref(used), None)
        code = c.get_last_error()
        if not ok and code != 234:
            break
        n = struct.unpack_from("<I", out.raw)[0]
        count += n
        vcn = struct.unpack_from("<q", out.raw, 16 + 16 * (n - 1))[0]
        if ok:
            break
    k.CloseHandle(h)
    return count or None


def battery(path, name):
    size = os.path.getsize(path)
    note(f"{name} | archivo", dict(gb=round(size / 1e9, 1), fragmentos=extents(path)))
    for label, block, threads, order in (
        ("como CrystalDiskMark: 1 MiB seguido, 8 a la vez", MIB, 8, "seguido"),
        ("128 KiB seguido, 32 a la vez", MIB // 8, 32, "seguido"),
        ("como KiboEngine: 2 MiB salteado, 4 a la vez", 2 * MIB, 4, "azar"),
        ("1 MiB seguido, 1 a la vez", MIB, 1, "seguido"),
    ):
        note(f"{name} | {label}", read([path], block, threads, order=order)[0])


def fresh(folder, gb):
    """Archivo nuevo con datos al azar."""
    path = Path(folder) / f"kibo-prueba-{os.getpid()}.tmp"
    data, begin = os.urandom(64 * MIB), time.perf_counter()
    with open(path, "wb", buffering=0) as f:
        for i in range(int(gb * 1e9) // len(data)):
            cut = (i * 4096 * 37) % len(data)
            f.write(data[cut:] + data[:cut])
        os.fsync(f.fileno())
    return path, round(os.path.getsize(path) / (time.perf_counter() - begin) / 1e9, 2)


def free(folder):
    a = c.c_ulonglong()
    k.GetDiskFreeSpaceExW(str(folder), c.byref(a), None, None)
    return a.value / 1e9


FACTS = {
    "discos": "Get-PhysicalDisk | Select DeviceId,FriendlyName,FirmwareVersion,BusType,Size,HealthStatus | ConvertTo-Json -Compress",
    "letras": "Get-Partition | ? DriveLetter | Select DriveLetter,DiskNumber,Size | ConvertTo-Json -Compress",
    "volumenes": "Get-Volume | ? DriveLetter | Select DriveLetter,FileSystem,AllocationUnitSize,Size,SizeRemaining | ConvertTo-Json -Compress",
    "conexion": "Get-PnpDevice -PresentOnly -Class SCSIAdapter | % { $d=$_; $o=[ordered]@{nombre=$d.FriendlyName;id=$d.InstanceId}; "
    "Get-PnpDeviceProperty -InstanceId $d.InstanceId | ? KeyName -match 'PciDevice_(Current|Max)Link|Device_DriverVersion|Device_Service|Children' "
    "| % { $o[$_.KeyName -replace 'DEVPKEY_','']=[string]$_.Data }; [pscustomobject]$o } | ConvertTo-Json -Compress",
    "discos y su controlador": "Get-PnpDevice -PresentOnly -Class DiskDrive | % { [pscustomobject]@{nombre=$_.FriendlyName;"
    "padre=(Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_Parent).Data} } | ConvertTo-Json -Compress",
    "cifrado": "$s=New-Object -ComObject Shell.Application; 'C:','D:' | % { $_ + ' ' + "
    "$s.NameSpace($_ + '\\').Self.ExtendedProperty('System.Volume.BitLockerProtection') }",
    "plan de energia": "powercfg /getactivescheme",
    "ahorro PCIe": "powercfg /query SCHEME_CURRENT SUB_PCIEXPRESS ASPM | Select-String '0x'",
    "bateria": "Get-CimInstance Win32_Battery | Select BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json -Compress",
    "equipo": "$c=Get-CimInstance Win32_ComputerSystem; $o=Get-CimInstance Win32_OperatingSystem; $c.Manufacturer+' '+$c.Model+' '+$o.Caption+' '+$o.BuildNumber",
    "antivirus": "Get-MpComputerStatus | Select RealTimeProtectionEnabled,AMRunningMode | ConvertTo-Json -Compress",
    "actividad de discos": "Get-CimInstance Win32_PerfFormattedData_PerfDisk_PhysicalDisk | Select Name,PercentDiskTime,DiskReadBytesPersec,DiskWriteBytesPersec | ConvertTo-Json -Compress",
}


def main():
    where = ROOT / "artifacts" / "discos" / time.strftime("%Y%m%d-%H%M%S")
    where.mkdir(parents=True)
    temporary = []
    try:
        for name, command in FACTS.items():
            try:
                note(name, shell(command))
            except Exception as exc:
                note(name, f"sin dato: {exc}")
        old = [max(f.glob("**/*.safetensors"), key=os.path.getsize) for f in sorted((ROOT / "models").iterdir()) if f.is_dir() and any(f.glob("**/*.safetensors"))]
        for path in old:
            name = path.relative_to(ROOT / "models").parts[0]
            battery(path, f"D: {name}")
        spin = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(4)]
        time.sleep(1)
        note("D: con el procesador ocupado (evita que se duerma), 1 MiB seguido, 8 a la vez", read([old[0]], MIB, 8, order="seguido")[0])
        [p.kill() for p in spin]
        new = {}
        for letter, folder in (("D:", ROOT / "scratch"), ("C:", tempfile.gettempdir())):
            note(f"{letter} libre, GB", round(free(folder), 1))
            if free(folder) < 9:
                continue
            path, speed = fresh(folder, 4)
            temporary.append(path)
            new[letter] = path
            note(f"{letter} archivo nuevo | escribir", speed)
            time.sleep(5)
            battery(path, f"{letter} archivo nuevo")
        if "C:" in new:
            big = next(p for p in old if "gpt-oss-120b" in str(p) or p is old[-1])
            note("C: y D: a la vez, 2 MiB salteado, 4 a la vez en cada uno", read([new["C:"], big], 2 * MIB, 4, 5))
            note("C: y D: a la vez, 1 MiB seguido, 8 a la vez en cada uno", read([new["C:"], big], MIB, 8, 5, "seguido"))
        time.sleep(3)
        note("D: repeticion al final", read([old[0]], MIB, 8, order="seguido")[0])
        note("terminado", True)
    except BaseException as exc:
        note("error", repr(exc))
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)
        (where / "resultado.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    main()
