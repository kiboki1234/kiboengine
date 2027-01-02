"""Abre KiboEngine en su propia ventana.

    python -m kiboengine.app              ventana
    python -m kiboengine.app --servidor   solo el servidor, para usar la API desde otros programas

La ventana es Microsoft Edge en modo aplicación, que ya viene con Windows; en Linux, Chrome o Chromium. Si no hay
ninguno, se abre en el navegador.
Al cerrarla, el programa termina en unos minutos, salvo que quede un vídeo o una descarga en marcha.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from .. import __version__
from .jobs import HIDDEN
from .server import PORT, serve

QUIET = 150  # segundos sin noticias de la ventana
CLOSED = 12  # los mismos, si consta que se cerró


def splash(text=None):
    """Cambia el texto de la ventana de carga que abrió KiboEngine.exe, o la cierra."""
    box = os.environ.get("KIBO_CARGA")
    if os.name != "nt" or not box:
        return
    import ctypes

    user = ctypes.windll.user32
    if text is None:
        os.environ.pop("KIBO_CARGA")
        user.PostMessageW(ctypes.c_void_p(int(box)), 0x10, None, None)  # WM_CLOSE
    else:
        user.SendMessageTimeoutW(ctypes.c_void_p(int(box)), 0x0C, None, ctypes.c_wchar_p(text), 2, 500, None)  # WM_SETTEXT


def local(port, path, data=None):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=3) as r:
        return json.load(r)


def alive(port):
    """Estado de la copia que ya esté abierta, o None."""
    try:
        state = local(port, "/api/estado")
        return state if "version" in state else None
    except (OSError, ValueError):
        return None


def working(state):
    chat = state.get("chat") or {}
    return (
        any(j.get("status") in ("en marcha", "en cola") for j in state.get("jobs", []))
        or bool(state.get("agent"))
        or bool(state.get("downloads"))
        or bool((state.get("bench") or {}).get("running"))
        or bool((state.get("graphics") or {}).get("installing"))
        or chat.get("state") in ("respondiendo", "cargando")
    )


def replace(port, wait=20):
    """Cierra la copia abierta, de otra versión, para que se vea la que el usuario acaba de abrir."""
    try:
        local(port, "/api/salir", b"{}")
    except (OSError, ValueError):
        pass
    end = time.time() + wait
    while time.time() < end:
        if not alive(port):
            time.sleep(1)  # margen para que suelte el puerto y la memoria del modelo
            return True
        time.sleep(0.5)
    return False


def browser():
    if os.name == "nt":
        for base in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
            for tail in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"):
                path = Path(os.environ.get(base, "")) / tail
                if path.is_file():
                    return str(path)
    return next((p for n in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge", "microsoft-edge-stable", "brave-browser") if (p := shutil.which(n))), None)


def window(url, home):
    exe = browser()
    if not exe:
        return webbrowser.open(url)
    profile = home / ".ventana"
    args = [f"--app={url}", f"--user-data-dir={profile}", "--window-size=1240,820", "--no-first-run", "--no-default-browser-check"]
    # Minimizada, la ventana debe seguir avisando de que está abierta.
    args += ["--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-features=msSleepingTabs,Translate"]
    if os.name != "nt":
        args += ["--class=KiboEngine"]  # para que el escritorio le ponga su icono
    return subprocess.Popen([exe, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **HIDDEN)


def shortcut(home):
    """Acceso directo en el escritorio, sin consola. En Linux, en el menú de aplicaciones."""
    if os.name != "nt":
        from .linux import shortcut

        return shortcut(home)
    script = (
        "$s=(New-Object -ComObject WScript.Shell);"
        "$p=Join-Path ([Environment]::GetFolderPath('Desktop')) 'KiboEngine.lnk';"
        "$l=$s.CreateShortcut($p);$l.TargetPath=$env:KIBO_TARGET;$l.WorkingDirectory=$env:KIBO_HOME;"
        "$l.IconLocation=$env:KIBO_ICON;$l.WindowStyle=7;$l.Save();$p"
    )
    program = Path(os.environ["KIBO_INSTALL"]) / "KiboEngine.exe" if "KIBO_INSTALL" in os.environ else home / "KiboEngine.cmd"
    # Windows guarda los iconos según su ruta. Con la versión en el nombre, uno nuevo se ve enseguida.
    icon = program.parent / f"icono-{__version__}.ico"
    if "KIBO_INSTALL" not in os.environ:
        icon = home / ".ventana" / icon.name
        icon.parent.mkdir(exist_ok=True)
        shutil.copyfile(Path(__file__).parent / "web" / "icono.ico", icon)
    env = {**os.environ, "KIBO_TARGET": str(program), "KIBO_HOME": str(program.parent), "KIBO_ICON": str(icon)}
    done = subprocess.run(["powershell", "-NoProfile", "-Command", script], env=env, capture_output=True, text=True, timeout=30, **HIDDEN)
    if done.returncode:
        raise ValueError("No se pudo crear el acceso directo")
    return done.stdout.strip()


def complain(text):
    """Sin consola, un fallo al arrancar tiene que verse en alguna parte."""
    print(text, flush=True)
    splash()
    if os.name == "nt":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, "KiboEngine", 0x10)


def data_folder():
    """Carpeta de modelos y creaciones: la que se eligió al instalar, o la actual en una copia de desarrollo."""
    install = os.environ.get("KIBO_INSTALL")
    if not install:
        return Path.cwd()
    try:
        chosen = Path((Path(install) / "carpeta.txt").read_text(encoding="utf-16").strip())
        chosen.mkdir(parents=True, exist_ok=True)
        return chosen
    except (OSError, UnicodeError):
        fallback = Path.home() / "KiboEngine"
        fallback.mkdir(exist_ok=True)
        return fallback


def main(argv=None):
    p = argparse.ArgumentParser(prog="kiboengine app", description=__doc__.split("\n")[0])
    p.add_argument("--home", type=Path, help="Carpeta con models, creaciones y conversaciones")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--servidor", action="store_true", help="Sin ventana, hasta que se cierre con Ctrl+C")
    a = p.parse_args(argv)
    home, url = (a.home or data_folder()).resolve(), f"http://127.0.0.1:{a.port}/"
    if sys.stdout is None:  # sin consola
        sys.stdout = sys.stderr = open(home / "app.log", "a", encoding="utf-8")  # noqa: SIM115
    if state := alive(a.port):
        other = state["version"] != __version__
        if other:
            splash("Cerrando la versión anterior")
        if not other or working(state) or not replace(a.port):
            if not a.servidor:
                window(url, home)
                if other:
                    complain(f"Sigue abierta la versión {state['version']} porque está trabajando. Cuando termine, ciérrala del todo y abre de nuevo la {__version__}.")
            return
    splash("Preparando el motor")
    try:
        server = serve(home, a.port)
    except OSError as exc:
        return complain(f"No se pudo abrir KiboEngine en el puerto {a.port}. Puede que otro programa lo use.\n\n{exc}")
    app = server.RequestHandlerClass.app
    if os.name != "nt":  # al cerrar la sesión o la terminal, que también se cierren los modelos
        for name in ("SIGTERM", "SIGHUP"):
            signal.signal(getattr(signal, name), lambda *_: app.leaving.set())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"KiboEngine en {url}", flush=True)
    if os.environ.get("KIBO_CARGA"):  # con la ventana de carga a la vista, la aplicación se abre ya preparada
        splash("Revisando tus modelos")
        try:
            app.models()
        except Exception as exc:  # noqa: BLE001 - la aplicación lo explicará mejor
            print(f"Modelos sin revisar: {exc}", flush=True)
        splash("Abriendo la ventana")
    app.seen = time.time()
    shown = None if a.servidor else window(url, home)
    app.shown.wait(0 if a.servidor or not os.environ.get("KIBO_CARGA") else 25)
    splash()

    def quiet():
        closed = isinstance(shown, subprocess.Popen) and shown.poll() is not None
        return time.time() - app.seen > (CLOSED if closed else QUIET)

    try:
        while not app.leaving.is_set() and (a.servidor or app.busy() or not quiet()):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        server.shutdown()


if __name__ == "__main__":
    main()
