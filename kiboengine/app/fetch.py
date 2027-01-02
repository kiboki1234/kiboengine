"""Descarga un modelo en un proceso aparte, para poder pausarlo. Se reanuda repitiendo la orden."""

import json
import os
import sys
import time
from pathlib import Path

from .library import MARK


PATIENCE = 3 * 3600  # segundos sin recibir nada antes de rendirse


def held(folder):
    return sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file())


def offline(exc):
    """True si es un corte de red o del servidor, que se arregla esperando."""
    code = getattr(getattr(exc, "response", None), "status_code", None)
    if code:
        return code >= 500 or code == 429
    kind = type(exc)
    return isinstance(exc, (ConnectionError, TimeoutError)) or kind.__module__.startswith(("httpx", "httpcore", "requests")) or kind.__name__ == "LocalEntryNotFoundError"


def main():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    # Desde la 1.20, o antes, huggingface_hub tampoco continúa por HTTP: por eso se usa una anterior a la 1.17.
    # hf_xet vacía al reanudar los archivos que estaban a medias. Por HTTP se sigue desde el último byte.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import HfApi, snapshot_download

    models = Path(sys.argv[1])
    folder = models / sys.argv[2]
    mark = folder / MARK
    card = json.loads(mark.read_text(encoding="utf-8"))
    sign = folder / ".cache/kibo-http"
    if not sign.exists():  # restos de hf_xet: no se sabe qué partes están escritas
        for old in (folder / ".cache").rglob("*.incomplete"):
            old.unlink()
        sign.parent.mkdir(exist_ok=True)
        sign.touch()
    try:
        from fnmatch import fnmatch

        total = 0
        for s in card["sources"]:
            files = HfApi().model_info(s["repo"], files_metadata=True).siblings
            for f in files:
                wanted = not s.get("allow") or any(fnmatch(f.rfilename, p) for p in s["allow"])
                total += (f.size or 0) if wanted and not any(fnmatch(f.rfilename, p) for p in s.get("ignore") or []) else 0
        card["bytes"] = total
        mark.write_text(json.dumps(card), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - el tamaño solo sirve para la barra
        print(f"Tamaño sin confirmar: {exc}", flush=True)
    size, last = held(folder), time.time()
    while True:
        try:
            for s in card["sources"]:
                print(f"Descargando {s['repo']}", flush=True)
                snapshot_download(
                    s["repo"], local_dir=models / s.get("to", sys.argv[2]), allow_patterns=s.get("allow"), ignore_patterns=s.get("ignore"), max_workers=4
                )
            break
        except Exception as exc:  # noqa: BLE001 - cualquier corte de red se reintenta
            if (now := held(folder)) > size:
                size, last = now, time.time()
            lost = offline(exc)
            if time.time() - last > (PATIENCE if lost else 60):
                raise SystemExit(f"No se pudo terminar la descarga: {type(exc).__name__}: {exc}") from exc
            print(f"Corte: {exc}. Reintento", flush=True)
            time.sleep(10)
    if card.get("engine") == "sonido":  # para que después funcione sin internet
        from ..sonido import engine

        try:
            engine(lambda t: print(t, flush=True))
        except ValueError as exc:  # se intentará otra vez al usarlo
            print(exc, flush=True)
    mark.unlink()
    print("Descarga completa", flush=True)


if __name__ == "__main__":
    main()
