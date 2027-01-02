"""Lo que en Linux se hace de otra forma: accesos directos, elegir y abrir carpetas, y reconocer la tarjeta."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ICON = Path(__file__).parent / "web" / "icono.svg"


def quoted(text):
    """Un argumento de la línea Exec, según la especificación de los archivos .desktop."""
    for a, b in (("\\", "\\\\\\\\"), ('"', '\\\\"'), ("`", "\\\\`"), ("$", "\\\\$"), ("%", "%%")):
        text = text.replace(a, b)
    return f'"{text}"'


def shortcut(home):
    """Añade KiboEngine al menú de aplicaciones del usuario. Devuelve el archivo creado."""
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    image = os.environ.get("APPIMAGE")  # la ruta del archivo que se abrió, no la carpeta temporal donde se monta
    command = [image] if image else [sys.executable, "-m", "kiboengine", "app"]
    icon, entry = data / "icons/hicolor/scalable/apps/kiboengine.svg", data / "applications/kiboengine.desktop"
    for path in (icon, entry):
        path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ICON, icon)
    entry.write_text(
        "[Desktop Entry]\nType=Application\nName=KiboEngine\nComment=Modelos de IA en tu propio PC\nTerminal=false\nCategories=Utility;Science;\n"
        f"Icon={icon}\nStartupWMClass=KiboEngine\nExec={' '.join(map(quoted, [*command, '--home', str(home)]))}\n",
        encoding="utf-8",
    )
    return str(entry)


def pick(title):
    """Ventana del escritorio para elegir una carpeta. Vacío si se cancela."""
    if tool := shutil.which("zenity"):
        command = [tool, "--file-selection", "--directory", f"--title={title}"]
    elif tool := shutil.which("kdialog"):
        command = [tool, "--title", title, "--getexistingdirectory", str(Path.home())]
    else:
        raise ValueError("Escribe la ruta de la carpeta")
    done = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", timeout=600, check=False)
    if done.returncode not in (0, 1):  # 1 es cancelar
        raise ValueError("No se pudo abrir la ventana. Escribe la ruta de la carpeta")
    return done.stdout.strip()


def reveal(folder):
    tool = shutil.which("xdg-open")
    if not tool:
        raise ValueError(f"Está en {folder}")
    subprocess.Popen([tool, str(folder)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def nvidia_card(root="/sys/bus/pci/devices"):
    """Si hay una tarjeta gráfica NVIDIA conectada, aunque no tenga su controlador."""
    try:
        for card in Path(root).iterdir():
            if (card / "vendor").read_text().strip() == "0x10de" and (card / "class").read_text().startswith("0x03"):  # clase PCI 03: pantalla
                return True
    except OSError:
        pass
    return False
