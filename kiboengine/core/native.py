"""Puente con el motor nativo de ``swarm.cpp``."""

import ctypes
import os
import platform
from pathlib import Path

SECTOR = 4096
ARM = platform.machine().lower() in ("aarch64", "arm64")
MIB = 2**20


class Job(ctypes.Structure):
    _fields_ = [
        *((k, ctypes.c_void_p) for k in ("ticket", "up_blocks", "up_scales", "down_blocks", "down_scales")),
        *((k, ctypes.c_void_p) for k in ("up_bias", "down_bias", "x", "out")),
        *((k, ctypes.c_int64) for k in ("n", "inner", "hidden", "id", "kind")),
        ("pick", ctypes.c_void_p),
    ]


class Attend(ctypes.Structure):
    _fields_ = [
        *((k, ctypes.c_void_p) for k in ("q", "keys", "values", "sinks", "out")),
        *((k, ctypes.c_int64) for k in ("n", "heads", "groups", "d", "room", "start", "window")),
        ("scale", ctypes.c_float),
    ]


class Layer(ctypes.Structure):
    """Una capa de Gemma 4 para un token. Los pesos no cambian: solo se actualizan los campos del momento."""

    _fields_ = [
        *((k, ctypes.c_void_p) for k in ("x", "q", "k", "v", "o", "gate", "up", "down")),
        *((k, ctypes.c_void_p) for k in ("attn_norm", "q_norm", "k_norm", "post_attention", "ffn_norm", "post1", "pre2", "post2", "post")),
        *((k, ctypes.c_void_p) for k in ("router", "next", "each", "keys", "values", "cos", "sin", "sinks", "mix", "guess", "ids", "weight")),
        *((k, ctypes.c_int64) for k in ("h", "heads", "groups", "d", "room", "at", "window", "dense", "inner", "experts", "top")),
        ("eps", ctypes.c_float),
        ("scale", ctypes.c_float),
        *((k, ctypes.c_uint64) for k in ("g_ask", "g_o", "g_gate", "g_down", "g_norms", "g_keys", "g_values")),
        ("ring", ctypes.c_int64),
        ("pos", ctypes.c_int64),
        ("board", ctypes.c_void_p),
        ("form", ctypes.c_int64),  # distinto de cero: una capa corriente, sin lo propio de Gemma
        ("ask_form", ctypes.c_int64),
        ("next_norm", ctypes.c_void_p),
        ("third", ctypes.c_void_p),
        ("share", ctypes.c_void_p),
        ("g_fixed", ctypes.c_uint64),
        ("fixed_form", ctypes.c_int64),
    ]


class Dense3(ctypes.Structure):
    """Una capa de un modelo denso de tres valores. Igual que Dense3 en ternary.inc."""

    _fields_ = [
        *((k, ctypes.c_void_p) for k in ("attn_norm", "ffn_norm", "signs_h", "signs_v", "signs_f")),
        ("ask", ctypes.c_void_p * 3),
        *((k, ctypes.c_void_p) for k in ("out", "gate", "up", "down", "alpha", "beta", "bias", "decay", "conv", "head_norm")),
        *((k, ctypes.c_void_p) for k in ("q_norm", "k_norm", "cos", "sin", "sinks", "past", "state", "keys", "values")),
        *((k, ctypes.c_int64) for k in ("h", "wide", "mid")),
        ("ask_rows", ctypes.c_int64 * 3),
        *((k, ctypes.c_int64) for k in ("heads", "groups", "d", "room", "at", "turn", "linear", "after", "grouped")),
        ("eps", ctypes.c_float),
    ]


def supported():
    """El motor se compila con AVX2. Sin él, Windows cerraría el programa sin explicación."""
    if ARM:
        return True
    if os.name == "nt":
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
    try:
        return "avx2" in Path("/proc/cpuinfo").read_text()
    except OSError:
        return True


def native():
    if not supported():
        raise RuntimeError("Este procesador no tiene AVX2, que el motor necesita")
    name = "_swarm.dll" if os.name == "nt" else "_swarm-arm64.so" if ARM else "_swarm.so"
    path = Path(__file__).parents[1] / name
    if not path.exists():
        raise RuntimeError(f"Falta {name}. Ejecuta python scripts/build_swarm.py")
    lib = ctypes.CDLL(str(path))
    if lib.kibo_swarm_version() != 25:
        raise RuntimeError("Núcleo nativo de otra versión")
    P, N, I, L = ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int, ctypes.c_int64
    for name, result, *args in (
        ("mxfp4", None, P, N, P, P, P, N, N, P),
        ("bf16", None, P, N, P, N, N, N, N, P),
        ("gate", None, P, N, P),
        ("q4", None, P, N, P, N, N, P),
        ("q6", None, P, N, P, N, N, P),
        ("q6_rows", None, P, N, N, P),
        ("brief_input", None, P, N, P, P, P),
        ("many", None, P, N, P, N, N, I, P),
        ("lines", None, P, N, N, I, P),
        ("short", None, P, P, N, N, I, P),
        ("layer_begin", None, P, P),
        ("vigil_open", P, P, P, P, P, P, L, I),
        ("vigil_busy", None, P, I),
        ("vigil_touch", None, P, L),
        ("vigil_close", None, P),
        ("board_scores", I, P, P, P, N),
        ("board_experts", None, P, P, I, P),
        ("board_drop", I, P, P),
        ("layer_times", None, P, P),
        ("layer_end", I, P, P, I, P, P, P, P, P, I),
        ("gelu", None, P, P, N, P),
        ("silu", None, P, P, N, P),
        ("dense_rows", None, P, N, P, N, N, P),
        ("open", P, I, I),
        ("file", I, P, ctypes.c_wchar_p if os.name == "nt" else ctypes.c_char_p),
        ("read", P, P, I, P, P, P, P, P, I),
        ("load", P, P, I, P, P, P, P, L, I),
        ("twin", None, P, I, I, P, P, P, P, P),
        ("twin_bytes", L, P),
        ("twin_off", I, P),
        ("state", I, P, P),
        ("wait", I, P, P),
        ("raise", None, P, P),
        ("cancel", I, P, P),
        ("forget", None, P, P),
        ("start", None, P, P),
        ("collect", I, P, P, I),
        ("dense", None, P, P, N, P, N, N, P),
        ("sure", None, P, I, P, I, I, I, I, P),
        ("whole", None, P, N, P, N, N, I, P),
        ("dense_group", None, P, P, N, N, I, P, P, P),
        ("products", None, P, P, N, N, I, P, P, P, I),
        ("brief", I, P, N, N, P, P, P, P),
        ("brief_dense", None, P, P, P, N, N, P),
        ("attend", None, P, P),
        ("desk", P),
        ("desk_free", None, P),
        ("blend3", None, P, P, P, P, P, L, P),
        ("ask3", None, P, P, P, P, P, L, P),
        ("leave3", None, P, P, P, L, P),
        ("guess", I, P, I, I, P, I, P, P, ctypes.c_double, P, P, P),
        ("learn", None, P, P, I, P, I, P, P),
        ("share", ctypes.c_float, P, P, N),
        ("routes", None, P, P, N, N, P, N, P),
        ("picks", None, P, P, N, N, N, P, P),
        ("layer_choose", None, P, P, P),
        ("gates3", None, P, P, P, L, P),
        ("errand", I, P, ctypes.c_uint64, P, L, P, L, P, ctypes.c_uint64, L),
        ("dense3", None, P, P, P, P, L),
        ("scores3", None, P, P, P, P, L, L, P),
        ("trits", None, P, P, P, L, P, L, L, P),
        ("woven_bytes", L, L, L),
        ("weave", None, P, P, L, L, P),
        ("q2_row", None, P, N, P),
        ("play", I, P, P, L),
        ("round3", None, P, L, P, P),
        ("norm", None, P, P, N, N, P, N, ctypes.c_float, P),
        ("spin", None, P, P, N, N, N, P, P, P),
        ("pour", None, P, P, N, N, N, P, P, P, P),
        ("add", None, P, N, P, P, P, N),
        ("look", None, P, P, N, N, N, N, N, P, P, P),
        ("curve", None, P, P, N, I),
        ("even", None, P, P, N, N, P, P, ctypes.c_float, P),
        ("glance", None, P, N, P, P, P, P, N, N, N, P),
        ("slim", None, P, P, N, N, I, P, P, P, P, P),
        ("rank", None, P, P, N, P, N, N, P),
        ("stats", None, P, P),
        ("fail", None, P, L),
        ("close", None, P),
    ):
        function = getattr(lib, "kibo_" + name)
        function.argtypes, function.restype = args, result
    return lib
