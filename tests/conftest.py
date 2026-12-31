"""Las pruebas no deben escribir en la carpeta personal."""

import os
import platform
import tempfile

os.environ["KIBO_DATOS"] = tempfile.mkdtemp(prefix="kibo-pruebas-")

# Para compilar la tarjeta simulada: los x86 necesitan pedir la suma y multiplicación en un paso; los ARM ya la traen.
FMA = [] if platform.machine().lower() in ("arm64", "aarch64") else ["-mfma"]
