"""Las pruebas no deben escribir en la carpeta personal."""

import os
import tempfile

os.environ["KIBO_DATOS"] = tempfile.mkdtemp(prefix="kibo-pruebas-")
